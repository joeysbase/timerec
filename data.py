"""Point-in-time features for next-rating basket prediction."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SCHEDULES = {"live": 0, "15m": 900, "1h": 3600, "6h": 21600, "24h": 86400}


def load(path):
    with ZipFile(Path(path).expanduser()) as archive:
        raw = archive.read("ml-1m/ratings.dat")
    rows = np.fromstring(raw.replace(b"::", b" "), dtype=np.int64, sep=" ")
    if rows.size != 4 * 1000209:
        raise ValueError("Expected the original MovieLens 1M ratings file")
    return rows.reshape(-1, 4)


class Events:
    def __init__(self, rows, cuts=None):
        # Sort within user. Item order inside a timestamp has no meaning.
        user, movie, _, time = rows[np.lexsort((rows[:,1], rows[:,3], rows[:,0]))].T
        self.cuts = (np.quantile(time, [.8,.9], method="higher") if cuts is None
                     else np.asarray(cuts))
        catalog, counts = np.unique(movie[time < self.cuts[0]], return_counts=True)
        self.catalog = catalog
        # 0 is padding or outside the training catalog.
        lookup = np.zeros(movie.max()+1, dtype=np.int64)
        lookup[catalog] = np.arange(1, len(catalog)+1)
        self.item = lookup[movie]
        self.pop = np.r_[0, counts]
        self.offset = np.r_[0, np.flatnonzero((np.diff(user)!=0)|(np.diff(time)!=0))+1, len(user)]
        self.user = user[self.offset[:-1]]
        self.time = time[self.offset[:-1]]
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.user))+1, len(self.user)]
        self.first = np.repeat(self.starts[:-1], np.diff(self.starts))
        self.split = np.searchsorted(self.cuts, self.time, side="right")
        self.size = np.diff(self.offset)
        self.group = np.repeat(np.arange(len(self.user)), self.size)
        self.train = np.flatnonzero((self.split == 0) & (np.arange(len(self.user)) > self.first))
        self.known = np.add.reduceat((self.item>0).astype(int), self.offset[:-1])

    def history(self, targets, interval, length):
        """Return 1-based group indices, right aligned. Zero denotes padding."""
        end = targets.copy()
        if interval:
            boundary = self.time[targets] // interval * interval
            # Structured keys avoid accidentally searching across users.
            keys = np.rec.fromarrays([self.user, self.time])
            queries = np.rec.fromarrays([self.user[targets], boundary])
            end = np.searchsorted(keys, queries)
        indices = end[:,None] - np.arange(length,0,-1)
        valid = indices >= self.first[targets,None]
        return np.where(valid & (self.known[indices.clip(min=0)] > 0), indices+1, 0)

    def basket(self, g):
        return self.item[self.offset[g]:self.offset[g+1]]

    def seen(self, g):
        return self.item[self.offset[self.first[g]]:self.offset[g]]
