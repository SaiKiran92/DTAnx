"""Test networks of the paper."""
from .model import Link, Network


def nguyen_dupuis(demand=1800, T=132, Tm=80, tstar=60):
    """Nguyen--Dupuis network: 26 links (57 cells), 8 diverges, 4 OD pairs."""
    ln = [[1, 3], [2, 4], [3, 5], [3, 8], [4, 5], [4, 7], [5, 6], [6, 7], [6, 9], [7, 10], [8, 9], [8, 15],
          [9, 11], [10, 12], [10, 17], [11, 12], [11, 13], [12, 14], [13, 14], [13, 15], [14, 16], [15, 18],
          [16, 17], [16, 18], [17, 20], [18, 19]]
    lens = [2, 2, 2, 3, 1, 2, 2, 2, 1, 2, 2, 4, 2, 1, 5, 2, 3, 3, 2, 2, 2, 3, 2, 1, 2, 2]
    links = [Link('o1', 1, 0), Link('o2', 2, 0)] + [Link(a, b, n) for (a, b), n in zip(ln, lens)]
    dem = {('o1', 19): demand, ('o1', 20): demand, ('o2', 19): demand, ('o2', 20): demand}
    return Network(links, {'o1': 0, 'o2': 1}, [19, 20], dem, T=T, Tm=Tm, tstar=tstar)


def ziliaskopoulos(demand=1800, T=170, Tm=160, tstar=110):
    """Ziliaskopoulos network: 10 one-cell links, 2 diverges, 1 OD pair."""
    cells = {1: ('a', 'b'), 2: ('b', 'c'), 3: ('c', 'd'), 5: ('c', 'e'), 4: ('d', 'f'), 6: ('d', 'e'),
             7: ('e', 'g'), 8: ('g', 'f'), 9: ('f', 'h'), 10: ('h', 'D')}
    links = [Link('o', 'a', 0)] + [Link(a, b, 1) for c, (a, b) in sorted(cells.items())]
    return Network(links, {'o': 0}, ['D'], {('o', 'D'): demand}, T=T, Tm=Tm, tstar=tstar)


def single_queue(alpha=1.0, beta=0.5, gamma=2.0):
    """The point-queue example of the paper: demand 3 through a point queue with capacity 1
    and one step of free flow, departures at steps 0 and 1, desired arrival at step 2."""
    links = [Link('o', 'b', 0), Link('b', 'D', 1, Q=1.0, pq=True)]
    return Network(links, {'o': 0}, ['D'], {('o', 'D'): 3.0}, T=8, Tm=2, tstar=2.0,
                   alpha=alpha, beta=beta, gamma=gamma)
