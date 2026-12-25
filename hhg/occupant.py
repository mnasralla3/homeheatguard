"""Occupant profiles and the JOS-3 heat-strain trajectory."""
import numpy as np
import jos3

PROF = {'Young':dict(height=1.75,weight=75,age=35,sex='male'),'Older':dict(height=1.60,weight=62,age=78,sex='female')}
STEP=300; HOR=576
def jos_traj(prof, To, RH):
    m=jos3.JOS3(**PROF[prof]); m.Va=0.15; m.PAR=1.2; m.Icl=0.5; m.posture='sitting'
    m.To=24.0; m.RH=40.0; m.simulate(24, dtime=300)
    for k in range(len(To)):
        m.To=float(To[k]); m.RH=float(RH[k]); m.simulate(1, dtime=STEP)
    d=m.dict_results()
    return (np.array(d['TcrPelvis'][-len(To):]), np.array(d['Wle'][-len(To):]), np.array(d['CO'][-len(To):]))
