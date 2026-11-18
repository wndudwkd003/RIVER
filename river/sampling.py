import random

from torch.utils.data import Sampler


class PredicateRankingBatchSampler(Sampler):
    """Pack observed comparisons, optionally covering every edge each epoch.

    The default visits every row once and rotates comparison partners.
    all_pairs=True repeats rows across batches to cover every shared-source
    normal/OOC comparison. Each row appears once within a batch.
    """

    def __init__(self, dataset, batch_size, shuffle, seed, all_pairs=False):
        if batch_size < 2:
            raise ValueError("Predicate ranking requires --batch-size >= 2")
        self.batch_size, self.shuffle, self.seed, self.epoch = batch_size, shuffle, seed, 0
        self.all_pairs = all_pairs
        self.rows = [{key: row[key] for key in ("image", "text", "label")} for row in dataset]
        self.groups = {key: {} for key in ("image", "text")}
        for index, row in enumerate(self.rows):
            for key in self.groups:
                self.groups[key].setdefault(row[key], {0: [], 1: []})[int(row["label"])].append(index)

    def batches(self):
        rng = random.Random(self.seed + self.epoch)
        if self.all_pairs:
            yield from self.all_pair_batches(rng)
            return
        positives = [index for index, row in enumerate(self.rows) if int(row["label"]) == 0]
        candidates = {key: {source: list(group[1]) for source, group in groups.items()}
                      for key, groups in self.groups.items()}
        if self.shuffle:
            rng.shuffle(positives)
            for groups in candidates.values():
                for indices in groups.values():
                    rng.shuffle(indices)
        used, units = set(), []
        for index in positives:
            unit = [index]
            used.add(index)
            directions = [("image", "text"), ("text", "image")]
            if self.shuffle:
                rng.shuffle(directions)
            for fixed, changed in directions:
                if len(unit) == self.batch_size:
                    break
                row = self.rows[index]
                partner = next((other for other in candidates[fixed][row[fixed]]
                                if other not in used and self.rows[other][changed] != row[changed]), None)
                if partner is not None:
                    unit.append(partner)
                    used.add(partner)
            units.append(unit)
        units.extend([index] for index in range(len(self.rows)) if index not in used)
        if self.shuffle:
            rng.shuffle(units)
        batch = []
        for unit in units:
            if len(batch) + len(unit) > self.batch_size:
                yield batch
                batch = []
            batch.extend(unit)
        if batch:
            yield batch

    def all_pair_batches(self, rng):
        edges = []
        for fixed, changed in (("image", "text"), ("text", "image")):
            for group in self.groups[fixed].values():
                for positive in group[0]:
                    for negative in group[1]:
                        if self.rows[positive][changed] != self.rows[negative][changed]:
                            edges.append((positive, negative))
        if self.shuffle:
            rng.shuffle(edges)

        visited, batch, members = set(), [], set()
        for edge in edges:
            if len(members.union(edge)) > self.batch_size:
                yield batch
                batch, members = [], set()
            for index in edge:
                if index not in members:
                    batch.append(index)
                    members.add(index)
                    visited.add(index)

        remaining = [index for index in range(len(self.rows)) if index not in visited]
        if self.shuffle:
            rng.shuffle(remaining)
        for index in remaining:
            if len(batch) == self.batch_size:
                yield batch
                batch, members = [], set()
            batch.append(index)
            members.add(index)
        if batch:
            yield batch

    def __iter__(self):
        yield from self.batches()
        if self.shuffle:
            self.epoch += 1

    def __len__(self):
        return sum(1 for _ in self.batches())
