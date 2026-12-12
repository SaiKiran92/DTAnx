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


TNTP_URL = 'https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/{0}/{1}'


def _tntp_file(folder, fname, cache=None):
    """Read a file of the Transportation Networks for Research repository, downloading it once
    into a cache folder (default ~/.cache/dtanx)."""
    import os
    import urllib.request
    cache = cache or os.path.join(os.path.expanduser('~'), '.cache', 'dtanx')
    path = os.path.join(cache, folder, fname)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(TNTP_URL.format(folder, fname), timeout=60) as f:
            data = f.read()
        with open(path, 'wb') as g:
            g.write(data)
    with open(path) as f:
        return f.read()


def _parse_net(text):
    meta = {}
    rows = []
    body = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('<') and '>' in line:
            key, val = line[1:].split('>', 1)
            meta[key.strip()] = val.strip()
            if key.strip() == 'END OF METADATA':
                body = True
            continue
        if not body or not line or line.startswith('~'):
            continue
        f = line.rstrip(';').split()
        rows.append((int(f[0]), int(f[1]), float(f[2]), float(f[4])))   # tail, head, capacity, fft
    return meta, rows


def _parse_trips(text):
    od = {}
    o = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('Origin'):
            o = int(line.split()[1])
        elif o is not None and ':' in line:
            for item in line.split(';'):
                if ':' in item:
                    d, v = item.split(':')
                    if float(v) > 0 and int(d) != o:
                        od[(o, int(d))] = float(v)
    return od


def tntp_network(folder, prefix=None, scale=1.0, T=150, Tm=60, tstar=50, w=0.8, cache=None):
    """A network of the Transportation Networks for Research repository
    (https://github.com/bstabler/TransportationNetworks) as a cell transmission network.

    Each link gets max(1, round(free-flow time in minutes)) one-minute cells, capacity
    capacity/60 per step and storage 10/3 times capacity per cell, as on the paper's networks.
    Every node that is not a centroid becomes a merge, a one-step internal point queue of
    unlimited capacity, and a diverge, so that departures, arrivals and turns at the node are
    FIFO across approaches. Each zone gets an origin queue and, for its arrivals, a one-step
    exit link. Demand is the OD table times `scale`, spread over the departure window by the
    travellers' choices. Destination traffic uses only links that bring it strictly closer to
    its destination in free-flow time."""
    prefix = prefix or folder
    meta, rows = _parse_net(_tntp_file(folder, f'{prefix}_net.tntp', cache))
    od = _parse_trips(_tntp_file(folder, f'{prefix}_trips.tntp', cache))
    first_thru = int(meta.get('FIRST THRU NODE', 1))
    zones = sorted({o for o, _ in od} | {d for _, d in od})
    nodes = sorted({a for a, _, _, _ in rows} | {b for _, b, _, _ in rows})
    centroid = {v for v in nodes if v < first_thru}
    links, origins = [], {}

    def into(v):        # where traffic entering node v goes
        return ('s', v) if v in centroid else ('m', v)

    def outof(v):       # where traffic leaving node v comes from
        return ('d', v)

    for v in nodes:
        if v not in centroid:
            links.append(Link(('m', v), ('d', v), 1, Q=1e9, pq=True))
    for a, b, cap, fft in rows:
        Q = cap / 60.0
        links.append(Link(outof(a), into(b), max(1, int(round(fft))), Q=Q, N=Q * 10 / 3, w=w))
    for z in zones:
        origins[('o', z)] = len(links)
        links.append(Link(('o', z), ('d', z) if z in centroid else ('m', z), 0))
        if z not in centroid:
            links.append(Link(('d', z), ('s', z), 1, Q=1e9, pq=True))
    dests = sorted({('s', d) for _, d in od}, key=str)
    demand = {(('o', o), ('s', d)): scale * v for (o, d), v in od.items()}
    return Network(links, origins, dests, demand, T=T, Tm=Tm, tstar=tstar, routing='efficient')


def sioux_falls(scale=0.1, T=150, Tm=60, tstar=50, cache=None):
    """Sioux Falls: 24 nodes, 76 links, 24 zones (528 OD pairs). The data are downloaded from the
    Transportation Networks for Research repository on first use."""
    return tntp_network('SiouxFalls', scale=scale, T=T, Tm=Tm, tstar=tstar, cache=cache)
