# Three-route human BPA scheduling: practice, exploration, anchor calibration, bridge.
"""Human BPA pair selection with a strict minimum-gap Bridge route."""

import logging
import random
from collections import Counter

from config import Config
from services.comparison_graph import analyze_graph

logger = logging.getLogger("task_allocator")


class PairHistory(list):
    """One index per allocation, rather than rescanning history per proposed pair."""
    def __init__(self,rows):
        super().__init__(rows)
        self.pair_counts = Counter()
        self.draw_counts = Counter()
        self.nodes = set()
        for row in self:
            a,b = row.get("video1",row.get("sample_a")),row.get("video2",row.get("sample_b"))
            key = frozenset((a,b))
            self.nodes.update((a,b))
            self.pair_counts[key] += 1
            if row.get("result")=="draw":
                self.draw_counts[key] += 1


def indexed_history(history):
    return history if isinstance(history,PairHistory) else PairHistory(history)


class TaskAllocator:
    """Select human comparisons without changing latent scores.
    
    Practice pairs use fixed Anchors. Normal scheduling tries exploration, Anchor
    calibration and Bridge routes; last_route records the route actually used."""

    def select_pair(self, items, history, annotator_completed_tasks=0, dimension_stats=None, pair_total_counts=None):
        """Return (video_a, video_b, is_burn_in), or None if no pair can be assigned.
        
        annotator_completed_tasks is the per-subtask practice count supplied by the
        repository. The 50/30/20 mixture governs first choice; later fallback attempts
        mean realized route frequencies need not equal those probabilities."""
        history = indexed_history(history)
        self.last_route = None
        if len(items) < 2:
            logger.debug("select_pair: items < 2, returning None")
            return None

        if annotator_completed_tasks < Config.BURN_IN_MIN_TASKS:
            pair = self._burn_in_select(items, history)
            if pair is not None:
                logger.info("allocator burn-in selected pair=%s vs %s", pair[0], pair[1])
                self.last_route = "burn_in"
                return (pair[0], pair[1], True)
            logger.warning("burn-in: _burn_in_select returned None")
            return None

        non_golden_items = [item for item in items if not item.get("is_golden") and not item.get("is_stalled")]
        if not non_golden_items:
            logger.warning("allocator normal stage has <2 non-golden active items")
            return None

        logger.info(
            "allocator start items=%s history=%s non_golden=%s total_comparisons=%s current_ingest_batch_id=%s budget_ready=%s/%s stalled=%s",
            len(items),
            len(history),
            len(non_golden_items),
            int((dimension_stats or {}).get("total_comparisons", 0) or 0),
            (dimension_stats or {}).get("current_ingest_batch_id"),
            (dimension_stats or {}).get("budget_ready_count", 0),
            (dimension_stats or {}).get("total_videos", 0),
            (dimension_stats or {}).get("stalled_count", 0),
        )

        route_ratios = self._get_stage_route_ratios(dimension_stats)
        route_order = self._route_order_from_ratios(route_ratios)
        logger.info("allocator routes ratios=%s order=%s", route_ratios, route_order)
        for route_name in route_order:
            pair = self._run_route(route_name, items, history, non_golden_items, pair_total_counts or {})
            if pair is not None:
                logger.info("allocator route=%s selected pair=%s vs %s", route_name, pair[0], pair[1])
                self.last_route = route_name
                return (pair[0], pair[1], False)
            logger.info("allocator route=%s returned None", route_name)

        pair = self._fallback_pair(non_golden_items, history, pair_total_counts or {})
        if pair is not None:
            logger.info("allocator fallback selected pair=%s vs %s", pair[0], pair[1])
        else:
            logger.warning("allocator fallback returned None")
        self.last_route = "fallback" if pair else None
        return (pair[0], pair[1], False) if pair else None


    def _get_stage_route_ratios(self, dimension_stats=None):
        """Use the paper three-route first-choice mixture.

        The first attempted route follows:
        50% exploration-based TrueSkill routing, 30% anchor calibration, and
        20% bridge routing. No additional route participates in the scheduling mixture.
        """
        return {
            "exploration": 0.50,
            "anchor": 0.30,
            "bridge": 0.20,
        }

    @staticmethod
    def _route_order_from_ratios(route_ratios):
        # Draw the first route by mixture probability; try remaining routes as fallbacks.
        route_names = list(route_ratios.keys())
        weights = [max(0.0, float(route_ratios[name])) for name in route_names]
        if sum(weights) <= 0:
            return route_names
        primary = random.choices(route_names, weights=weights, k=1)[0]
        remaining = [name for name in route_names if name != primary]
        remaining.sort(key=lambda name: route_ratios[name], reverse=True)
        return [primary] + remaining



    def _run_route(self, route_name, items, history, non_golden_items, pair_total_counts=None):
        if route_name == "exploration":
            return self._exploration_select(non_golden_items, history, pair_total_counts)
        if route_name == "anchor":
            return self._anchor_crossfire_select(items, history, non_golden_items, pair_total_counts)
        if route_name == "bridge":
            return self._bridge_select(non_golden_items, history, pair_total_counts)
        return None

    @staticmethod
    def _pair_blocked(pair_key, history, total_pair_count=0):
        """Apply repetition/pair-saturation guards, not a sample convergence test."""
        history = indexed_history(history)
        recent_comparison_count = history.pair_counts[pair_key]
        draw_count = history.draw_counts[pair_key]
        draw_saturated = recent_comparison_count >= 3 and draw_count >= 2
        return total_pair_count >= Config.MAX_COMPARISONS_PER_PAIR or draw_saturated

    @staticmethod
    def _burn_in_select(items, history):
        """Choose an unseen Anchor pair for practice, preferring large human-score gaps.
        
        Gap fallbacks 3.0 -> 2.5 -> 2.0 apply only to practice availability; they do
        not relax the minimum gap for normal Bridge sampling."""
        golden_items = [item for item in items if item.get("is_golden") and item.get("golden_score") is not None]
        if len(golden_items) < 2:
            return None
        recent_set = {frozenset((entry.get("video1", ""), entry.get("video2", ""))) for entry in history}
        thresholds = [
            Config.BURN_IN_SCORE_GAP_THRESHOLD,
            Config.BURN_IN_SCORE_GAP_FALLBACK_1,
            Config.BURN_IN_SCORE_GAP_FALLBACK_2,
        ]
        curriculum = []
        seen_pairs = set()
        for min_gap in thresholds:
            level_pairs = []
            for i in range(len(golden_items)):
                for j in range(i + 1, len(golden_items)):
                    score_a = float(golden_items[i]["golden_score"])
                    score_b = float(golden_items[j]["golden_score"])
                    gap = abs(score_a - score_b)
                    if gap < min_gap:
                        continue
                    pair = (golden_items[i]["video_filename"], golden_items[j]["video_filename"])
                    pair_key = frozenset(pair)
                    if pair_key in recent_set or pair_key in seen_pairs:
                        continue
                    level_pairs.append((gap, pair))
            level_pairs.sort(key=lambda row: (-row[0], row[1][0], row[1][1]))
            for gap, pair in level_pairs:
                pair_key = frozenset(pair)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                curriculum.append(pair)
        return curriculum[0] if curriculum else None

    @staticmethod
    def _exploration_select(items, history, pair_total_counts=None):
        """Prioritize high provisional sigma, then compare nearby provisional scores.
        
        ROUTE_TOPK_SIGMA bounds the primary shortlist and ROUTE_NEIGHBOR_TOPK
        bounds nearby opponents; pair caps are checked before accepting a pair."""
        history = indexed_history(history)
        if len(items) < 2:
            return None
        primary_candidates = sorted(
            items,
            key=lambda item: (-float(item.get("sigma", Config.TRUESKILL_SIGMA)), int(item.get("comparison_count", 0))),
        )[: max(2, min(len(items), Config.ROUTE_TOPK_SIGMA))]
        for primary in primary_candidates:
            neighbors = sorted(
                [item for item in items if item["video_filename"] != primary["video_filename"]],
                key=lambda item: abs(float(item.get("mu", Config.TRUESKILL_MU)) - float(primary.get("mu", Config.TRUESKILL_MU))),
            )[: max(2, min(len(items) - 1, Config.ROUTE_NEIGHBOR_TOPK))]
            for neighbor in neighbors:
                pair = (primary["video_filename"], neighbor["video_filename"])
                if not TaskAllocator._pair_blocked(frozenset(pair), history, (pair_total_counts or {}).get(frozenset(pair), 0)):
                    return pair
        return None

    @staticmethod
    def _anchor_crossfire_select(all_items, history, non_golden_items, pair_total_counts=None):
        """Pair an uncertain candidate with a proximal fixed-human-score Anchor.
        
        The repository allows Anchor partners independently of ingest batch IDs and
        restores the Anchor after the ordinary provisional TrueSkill update."""
        history = indexed_history(history)
        golden_items = [item for item in all_items if item.get("is_golden") and item.get("golden_score") is not None]
        if not golden_items or not non_golden_items:
            return None
        primaries = sorted(
            non_golden_items,
            key=lambda item: (-float(item.get("sigma", Config.TRUESKILL_SIGMA)), int(item.get("comparison_count", 0))),
        )[: max(2, min(len(non_golden_items), Config.ROUTE_TOPK_SIGMA))]
        for primary in primaries:
            anchors = sorted(
                golden_items,
                key=lambda item: abs(float(item.get("golden_score", Config.TRUESKILL_MU)) - float(primary.get("mu", Config.TRUESKILL_MU))),
            )[: max(1, min(len(golden_items), Config.ANCHOR_MATCH_TOPK))]
            for anchor in anchors:
                pair = (primary["video_filename"], anchor["video_filename"])
                if not TaskAllocator._pair_blocked(frozenset(pair), history, (pair_total_counts or {}).get(frozenset(pair), 0)):
                    return pair
        return None

    @staticmethod
    def _bridge_select(items, history, pair_total_counts=None):
        # Retain paths through anchors and candidates outside the unlocked shortlist.
        """Choose candidate pairs with absolute provisional score gap at least 3.
        
        There are no fixed high/low score bands or maximum gap. Connectivity retains
        paths through ALL history endpoints, including Anchors and samples outside
        the unlocked shortlist. Cross-component pairs are preferred; among eligible
        pairs, gaps near the minimum are ranked first and one of the top three is sampled.
        If none qualify, return None so another route can be tried explicitly."""
        history = indexed_history(history)
        nodes = history.nodes | {x["video_filename"] for x in items}
        labels = analyze_graph(history, sorted(x for x in nodes if x is not None))["component_labels"]
        candidates = []
        for i, a in enumerate(items):
            for b in items[i+1:]:
                gap = abs(float(a.get("mu",5))-float(b.get("mu",5)))
                if gap < Config.BRIDGE_MIN_MU_GAP:
                    continue
                pair = (a["video_filename"], b["video_filename"])
                if TaskAllocator._pair_blocked(frozenset(pair),history,(pair_total_counts or {}).get(frozenset(pair),0)):
                    continue
                across = labels[pair[0]] != labels[pair[1]]
                candidates.append((not across, gap-Config.BRIDGE_MIN_MU_GAP, pair))
        if not candidates:
            return None
        candidates.sort(key=lambda x:(x[0],x[1]))
        across_preference = candidates[0][0]
        shortlist = [x for x in candidates if x[0]==across_preference][:3]
        return random.choice(shortlist)[2]


    @staticmethod
    def _fallback_pair(items, history, pair_total_counts=None):
        history = indexed_history(history)
        if len(items) < 2:
            return None
        for index_a in range(len(items)):
            for index_b in range(index_a + 1, len(items)):
                pair = (items[index_a]["video_filename"], items[index_b]["video_filename"])
                if not TaskAllocator._pair_blocked(frozenset(pair), history, (pair_total_counts or {}).get(frozenset(pair), 0)):
                    return pair
        return None




