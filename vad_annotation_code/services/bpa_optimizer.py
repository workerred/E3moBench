"""Human BPA MAP estimator: paper Eqs. (4)-(9) and annotator Beta prior."""

import math
import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from services.comparison_graph import analyze_graph


def resolve_prior_settings(final_mode=False, prior_l2_weight=None, prior_decay=None):
    """Final mode is preserved as an explicit, non-paper-default weak prior."""
    lam = Config.FINAL_PRIOR_L2 if final_mode else Config.PRIOR_L2
    gamma = Config.FINAL_PRIOR_DECAY if final_mode else Config.PRIOR_DECAY
    return (lam if prior_l2_weight is None else prior_l2_weight,
            gamma if prior_decay is None else prior_decay)


def candidate_convergence(sigmas, golden_mask, threshold=None):
    """Apply the global stopping rule to every imported non-Anchor candidate.
    
    Input sigmas must be OFFLINE Fisher uncertainties, aligned with golden_mask.
    Anchor uncertainties are excluded so near-zero references cannot bias the mean.
    The strict threshold test is separate from optimizer early stopping and graph diagnostics."""
    threshold = Config.FISHER_SIGMA_THRESHOLD if threshold is None else threshold
    values = np.asarray(sigmas, dtype=float)[~np.asarray(golden_mask, dtype=bool)]
    mean = float(values.mean()) if len(values) else None
    return {"candidate_count": len(values), "mean_candidate_sigma": mean,
            "threshold": float(threshold),
            "complete": bool(len(values) and np.isfinite(values).all() and mean < threshold)}


class NightlyMLEOptimizer:
    """Compatibility name; the regularized objective is MAP, rather than pure MLE."""

    def __init__(self, alpha=10., beta_prior=2., lam_eta=1., delta=0.5,
                 lam_anchor=1., gamma_decay=0.01, epsilon_clip=1e-6,
                 learning_rate=0.01, max_epochs=2000, patience=50, device=None,
                 smoothing=None):
        """Set MAP and numerical controls for one perspective-dimension pool.
        
        alpha/beta_prior define Beta(10,2) on annotator reliability; lam_eta weights
        that prior. delta=0.5 initializes a LEARNED positive tie margin. lam_anchor
        and gamma_decay are lambda_0 and gamma in the adaptive score prior.
        epsilon_clip prevents log/division singularities; patience counts epochs
        without sufficient objective improvement, not annotation comparisons.
        smoothing is rho in Eq. (9), with 0.7 an explicit supplemental default."""
        if delta <= 0 or lam_anchor < 0 or gamma_decay < 0:
            raise ValueError("delta must be positive; prior coefficients must be nonnegative")
        if max_epochs < 1 or patience < 1 or learning_rate <= 0 or not 0 < epsilon_clip < 0.5:
            raise ValueError("Invalid optimizer controls")
        self.alpha, self.beta_prior, self.lam_eta = alpha, beta_prior, lam_eta
        self.delta, self.lam_anchor, self.gamma_decay = delta, lam_anchor, gamma_decay
        self.epsilon_clip, self.learning_rate = epsilon_clip, learning_rate
        self.max_epochs, self.patience = max_epochs, patience
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.smoothing = Config.UNCERTAINTY_SMOOTHING if smoothing is None else smoothing
        if not 0 <= self.smoothing <= 1:
            raise ValueError("Uncertainty smoothing must be in [0,1]")

    @staticmethod
    def outcome_probabilities(diff, delta):
        """Return [A wins, similar, B wins] probabilities for score difference A-B.
        
        The positive delta defines the similar region. These are the base p values;
        annotator reliability is applied separately to obtain the observed mixture q."""
        win = torch.sigmoid(diff-delta)
        lose = torch.sigmoid(-diff-delta)
        draw = torch.sigmoid(diff+delta)-torch.sigmoid(diff-delta)
        return torch.stack((win, draw, lose), dim=-1)

    def optimize(self, comparisons, sample_ids, prior_mus, golden_mask=None,
                 weights=None, previous_sigmas=None):
        """Fit a single pool using valid pairwise records and fixed bootstrap priors.
        
        comparisons: dictionaries with sample_a, sample_b, annotator and result
        (0=A higher, 1=similar, 2=B higher). weights are optional observation weights.
        sample_ids must contain ALL imported samples, including isolated candidates.
        prior_mus are fixed human scores for Anchors and bootstrap centers otherwise.
        previous_sigmas are from the preceding OFFLINE fit, never online TrueSkill.
        Returns aligned scores/sigmas, learned reliability and tie margin, effective
        settings and numerical termination reason. Global annotation completion is
        computed by candidate_convergence, independently of the converged flag."""
        n = len(sample_ids)
        if len(set(sample_ids)) != n or len(prior_mus) != n:
            raise ValueError("Sample IDs must be unique and align with prior_mus")
        prior = np.asarray(prior_mus, dtype=float)
        if not np.isfinite(prior).all() or ((prior < 1) | (prior > 9)).any():
            raise ValueError("Prior scores must be finite and within [1,9]")
        gold = np.zeros(n, dtype=bool) if golden_mask is None else np.asarray(golden_mask, dtype=bool)
        if gold.shape != (n,):
            raise ValueError("golden_mask shape mismatch")
        weights = np.asarray([c.get("weight",1.) for c in comparisons] if weights is None else weights, dtype=float)
        if weights.shape != (len(comparisons),) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Comparison weights must be finite, nonnegative, and aligned")
        # Step 1: exclude practice and zero-weight evidence before fitting.
        rows = [dict(c, weight=float(w)) for c,w in zip(comparisons,weights) if w > 0 and not c.get("is_burn_in")]
        index = {sid:i for i,sid in enumerate(sample_ids)}
        for c in rows:
            if c["sample_a"] not in index or c["sample_b"] not in index or c["sample_a"] == c["sample_b"] or c["result"] not in (0,1,2):
                raise ValueError("Invalid comparison endpoints or outcome")
        settings = {"prior_l2":self.lam_anchor,"prior_decay":self.gamma_decay,
                    "reliability_beta_prior":[self.alpha,self.beta_prior],"reliability_prior_weight":self.lam_eta,
                    "initial_tie_margin":self.delta,"learning_rate":self.learning_rate,
                    "max_epochs":self.max_epochs,"patience":self.patience,"epsilon":self.epsilon_clip,
                    "uncertainty_smoothing":self.smoothing,"sigma_min":Config.UNCERTAINTY_FLOOR,
                    "sigma_init":Config.TRUESKILL_SIGMA}
        if not rows:
            sigmas = np.full(n, Config.TRUESKILL_SIGMA)
            sigmas[gold] = Config.BURN_IN_GOLDEN_SIGMA
            return {"scores":prior.copy(),"sigmas":sigmas,"raw_sigmas":sigmas.copy(),
                    "annotator_reliability":{},"tie_margin":self.delta,"epochs":0,
                    "final_loss":0.,"converged":False,"termination_reason":"no_comparisons","settings":settings}

        # Step 2: align every imported sample/rater to tensors. Double precision
        # reduces cancellation for small similar-outcome probabilities.
        dtype = torch.float64
        raters = sorted({c["annotator"] for c in rows}, key=str)
        rater_index = {k:i for i,k in enumerate(raters)}
        ia = torch.tensor([index[c["sample_a"]] for c in rows],device=self.device)
        ib = torch.tensor([index[c["sample_b"]] for c in rows],device=self.device)
        outcomes = torch.tensor([c["result"] for c in rows],device=self.device)
        ik = torch.tensor([rater_index[c["annotator"]] for c in rows],device=self.device)
        weight_t = torch.tensor([c["weight"] for c in rows],dtype=dtype,device=self.device)
        counts = np.zeros(n)
        for c in rows:
            counts[index[c["sample_a"]]] += 1
            counts[index[c["sample_b"]]] += 1
        ref = torch.tensor(prior,dtype=dtype,device=self.device)
        mask = torch.tensor(gold,device=self.device)
        score = ref.clone().requires_grad_()
        # sigmoid(0)=0.5 gives the paper initial annotator reliability.
        eta_raw = torch.zeros(len(raters),dtype=dtype,device=self.device,requires_grad=True)
        # Inverse softplus initializes delta to 0.5; softplus keeps the jointly
        # learned margin positive without disconnecting it from gradients.
        delta_raw = torch.tensor(math.log(math.expm1(self.delta)),dtype=dtype,device=self.device,requires_grad=True)
        prior_weight = torch.tensor(self.lam_anchor/(1+self.gamma_decay*counts),dtype=dtype,device=self.device)
        adam = torch.optim.Adam([score,eta_raw,delta_raw],lr=self.learning_rate)

        def objective():
            eta = torch.sigmoid(eta_raw)
            delta = F.softplus(delta_raw)
            p = self.outcome_probabilities(score[ia]-score[ib],delta)
            # Eq. (5): reliability-weighted latent judgment plus uniform guessing.
            q = eta[ik,None]*p+(1-eta[ik,None])/3
            obs = q.gather(1,outcomes[:,None]).squeeze(1).clamp_min(self.epsilon_clip)
            nll = -(weight_t*torch.log(obs)).sum()
            # logsigmoid avoids singular Beta log terms at reliability boundaries.
            reliability_prior = -self.lam_eta*((self.alpha-1)*F.logsigmoid(eta_raw)+(self.beta_prior-1)*F.logsigmoid(-eta_raw)).sum()
            # Eq. (7): only candidates receive a score prior; Anchors are fixed.
            prior_loss = (prior_weight*(~mask)*(score-ref)**2).sum()
            return nll+reliability_prior+prior_loss

        # Step 3: optimize the full MAP objective and save scores/eta/delta
        # together at the same best state, not at mismatched iteration steps.
        best_loss = float("inf")
        best = None
        stale = 0
        reason = "max_epochs"
        for epoch in range(self.max_epochs):
            adam.zero_grad()
            loss = objective()
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError("BPA objective became non-finite")
            if value < best_loss-self.epsilon_clip:
                best_loss = value
                best = (score.detach().clone(),eta_raw.detach().clone(),delta_raw.detach().clone())
                stale = 0
            else:
                stale += 1
            if stale >= self.patience:
                reason = "early_stopping"
                break
            loss.backward()
            # Enforce hard Anchor constraints even when Adam has momentum.
            score.grad[mask] = 0
            adam.step()
            with torch.no_grad():
                score.clamp_(1.,9.)
                score[mask] = ref[mask]
        with torch.no_grad():
            last = float(objective())
            if last < best_loss:
                best_loss = last
                best = (score.detach().clone(),eta_raw.detach().clone(),delta_raw.detach().clone())
        final_scores = best[0].cpu().numpy().copy()
        reliability = {k:float(v) for k,v in zip(raters,torch.sigmoid(best[1]).cpu().numpy())}
        tie_margin = float(F.softplus(best[2]))
        # Step 4: derive Eq. (8) uncertainty from the fitted mixture likelihood,
        # then smooth against previous OFFLINE values rather than online ratings.
        raw_sigma = self._extract_fisher_sigmas(rows,sample_ids,final_scores,reliability,tie_margin)
        old = np.full(n,Config.TRUESKILL_SIGMA) if previous_sigmas is None else np.asarray(previous_sigmas,dtype=float)
        if old.shape != (n,) or not np.isfinite(old).all() or (old <= 0).any():
            raise ValueError("previous_sigmas must be finite positive values aligned with sample_ids")
        # Eq. (9): temporal smoothing followed by candidate uncertainty clipping.
        sigmas = np.clip(self.smoothing*raw_sigma+(1-self.smoothing)*old,
                         Config.UNCERTAINTY_FLOOR,Config.TRUESKILL_SIGMA)
        # An unobserved candidate must not appear certain from its bootstrap prior alone.
        sigmas[counts == 0] = Config.TRUESKILL_SIGMA
        sigmas[gold] = Config.BURN_IN_GOLDEN_SIGMA
        raw_sigma[gold] = Config.BURN_IN_GOLDEN_SIGMA
        return {"scores":final_scores,"sigmas":sigmas,"raw_sigmas":raw_sigma,
                "annotator_reliability":reliability,"tie_margin":tie_margin,
                "final_loss":best_loss,"epochs":epoch+1,"converged":reason=="early_stopping",
                "termination_reason":reason,"settings":settings}

    def _extract_fisher_sigmas(self,comparisons,sample_ids,scores,reliability=None,delta=None):
        """Compute raw diagonal empirical-Fisher uncertainty before Eq. (9) smoothing.
        
        For each observed outcome, q = eta*p + (1-eta)/3. Accumulate
        weight*(d log(q)/d mu_i)^2, then add 2*lambda_0/(1+gamma*N_i).
        The factor 2 is the curvature of the quadratic score prior. No extra
        TrueSkill beta or legacy scale factor belongs in this calculation.
        Reliability defaults to 0.5 only for standalone calls without a fitted map.
        This is a diagonal uncertainty approximation, not an empirical confidence interval."""
        idx = {sid:i for i,sid in enumerate(sample_ids)}
        counts = np.zeros(len(sample_ids))
        information = np.zeros(len(sample_ids))
        rows = [c for c in comparisons if not c.get("is_burn_in") and float(c.get("weight",1)) > 0]
        if rows:
            ia = [idx[c["sample_a"]] for c in rows]
            ib = [idx[c["sample_b"]] for c in rows]
            diff = torch.tensor(np.asarray(scores)[ia]-np.asarray(scores)[ib],dtype=torch.float64,requires_grad=True)
            p = self.outcome_probabilities(diff,self.delta if delta is None else delta)
            eta = torch.tensor([(reliability or {}).get(c["annotator"],0.5) for c in rows],dtype=torch.float64)
            q = eta[:,None]*p+(1-eta[:,None])/3
            observed = q[torch.arange(len(rows)),[c["result"] for c in rows]].clamp_min(self.epsilon_clip)
            # Independent score differences let one differentiation recover each
            # observation gradient. Endpoint signs disappear after squaring.
            grads = torch.autograd.grad(torch.log(observed).sum(),diff)[0].detach().numpy()
            for i,j,g,c in zip(ia,ib,grads,rows):
                counts[i] += 1
                counts[j] += 1
                information[i] += float(c.get("weight",1))*g*g
                information[j] += float(c.get("weight",1))*g*g
        # Quadratic-prior curvature adds precision; the factor 2 is essential.
        information += 2*self.lam_anchor/(1+self.gamma_decay*counts)
        return 1/np.sqrt(np.maximum(information,self.epsilon_clip))

    def check_graph_connectivity(self,comparisons,sample_ids):
        result = analyze_graph(comparisons,sample_ids)
        return result["min_comparisons"],result["is_connected"]

    def compute_global_delta_mu(self,current_scores,previous_scores):
        if previous_scores is None or len(current_scores)!=len(previous_scores):
            return float("inf")
        return float(np.mean(np.abs(np.asarray(current_scores)-np.asarray(previous_scores))))

    def compute_roi(self,sigma_before,sigma_after,day_comparisons):
        return max(0.,float(np.sum(sigma_before)-np.sum(sigma_after)))/day_comparisons if day_comparisons else 0.
