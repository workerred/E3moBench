# -*- coding: utf-8 -*-
"""Provisional online TrueSkill updates used only to schedule human comparisons."""
import trueskill
from trueskill import Rating, rate
from config import Config


class TrueSkillManager:
    """Wrap the TrueSkill library; the repository restores fixed Anchors after updates."""

    def __init__(self):
        """Configure the shared TrueSkill environment from Config.
        
        These parameters control provisional Gaussian updates, not the offline MAP objective."""
        trueskill.setup(
            mu=Config.TRUESKILL_MU,
            sigma=Config.TRUESKILL_SIGMA,
            beta=Config.TRUESKILL_BETA,
            tau=Config.TRUESKILL_TAU,
            draw_probability=Config.TRUESKILL_DRAW_PROBABILITY,
        )

    def create_initial_rating(self):
        """Return the fallback (mu, sigma) before any pairwise evidence is available."""
        return (Config.TRUESKILL_MU, Config.TRUESKILL_SIGMA)

    def update_ratings(self, video1_rating, video2_rating, result):
        """Update two provisional (mu, sigma) ratings from a three-way response.
        
        video1_greater and video2_greater encode opposite rankings; draw assigns equal
        ranks. The caller restores each Golden Anchor immediately after this update.
        Never use this returned sigma alone to declare the annotation subtask complete."""
        r1 = Rating(mu=video1_rating[0], sigma=video1_rating[1])
        r2 = Rating(mu=video2_rating[0], sigma=video2_rating[1])

        if result == "video1_greater":
            (new_r1,), (new_r2,) = rate([(r1,), (r2,)], ranks=[0, 1])
        elif result == "video2_greater":
            (new_r1,), (new_r2,) = rate([(r1,), (r2,)], ranks=[1, 0])
        elif result == "draw":
            (new_r1,), (new_r2,) = rate([(r1,), (r2,)], ranks=[0, 0])
        else:
            raise ValueError(f"Invalid comparison result: {result}")

        return (new_r1.mu, new_r1.sigma), (new_r2.mu, new_r2.sigma)

