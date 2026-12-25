"""Build the JOS-3 constant-exposure lookup, the HHG-Dose rates and the edge emulator tables."""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hhg.physiology import build_lookup, fit_emulator
from hhg.occupant import PROF

ROOT = os.path.join(os.path.dirname(__file__), '..')
if __name__ == '__main__':
    lut = build_lookup()
    pickle.dump(lut, open(os.path.join(ROOT, 'results', 'jos3_lookup.pkl'), 'wb'))
    tabs = {p: fit_emulator(lut, p) for p in PROF}
    np.savez(os.path.join(ROOT, 'results', 'emulator_tables.npz'),
             **{f'{p}_{k}': v for p, t in tabs.items() for k, v in t.items()})
    print('saved lookup and emulator tables')
