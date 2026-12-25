"""ISO 13790 5R1C top-floor zone model, archetypes and envelope variants."""
import numpy as np
import pandas as pd

BASE = {
 'Riyadh': dict(Uw=2.2, Ur=2.6, Ug=5.8, g=0.75, aw=0.5, ar=0.7, Aw_opq=82.0, Awin=14.0, ach=0.8, mass='heavy', win_split=dict(N=0.25,E=0.25,S=0.25,W=0.25)),
 'Amman':  dict(Uw=1.6, Ur=2.6, Ug=5.8, g=0.75, aw=0.4, ar=0.7, Aw_opq=82.0, Awin=14.0, ach=0.8, mass='very_heavy', win_split=dict(N=0.25,E=0.25,S=0.25,W=0.25)),
 'Belfast':dict(Uw=1.0, Ur=0.4, Ug=2.8, g=0.63, aw=0.6, ar=0.8, Aw_opq=78.0, Awin=18.0, ach=0.8, mass='medium', win_split=dict(N=0.25,E=0.25,S=0.25,W=0.25)),
}
MASS = {'medium':(2.5,165000.),'heavy':(3.0,260000.),'very_heavy':(3.5,370000.)}
VARIANTS = ['Base','RoofIns','WallIns','Shading','CoolRoof','NightVent','Combined']
def make_bldg(city, var):
    b = dict(BASE[city]); b['nv']=False; b['fsh']=0.7
    if var in ('RoofIns','Combined'): b['Ur']=0.3 if city!='Belfast' else 0.16
    if var in ('WallIns','Combined'): b['Uw']=0.5 if city!='Belfast' else 0.3
    if var in ('Shading','Combined'): b['fsh']=0.25
    if var in ('CoolRoof','Combined'): b['ar']=0.3
    if var in ('NightVent','Combined'): b['nv']=True
    return b
Af=100.; Hh=3.0; V=Af*Hh; Atot=4.5*Af; his=3.45; hms=9.1; rho_c=1200.
def simulate_zone(b, wx, sol, utc, power_on, dt=300.):
    Am_f, Cm_f = MASS[b['mass']]; Am=Am_f*Af; Cm=Cm_f*Af
    Htr_w = b['Ug']*b['Awin']; Hop = b['Uw']*b['Aw_opq'] + b['Ur']*Af
    Htr_ms = hms*Am; Htr_em = 1/(1/Hop - 1/Htr_ms); Htr_is = his*Atot
    idx = pd.date_range(wx.index[0], wx.index[-1], freq=f'{int(dt)}s')
    w = wx.reindex(wx.index.union(idx)).interpolate('time').reindex(idx)
    s = sol.reindex(sol.index.union(idx)).interpolate('time').reindex(idx)
    n=len(idx); Te=w['T'].values
    Qwin = b['g']*b['fsh']*0.9*sum(b['Awin']*b['win_split'][k]*s[k].values for k in 'NESW')
    Rse=0.04; hr=5*0.9; dTer=11.0; Awall_each=b['Aw_opq']/4
    Qop = sum(b['aw']*Rse*b['Uw']*Awall_each*s[k].values for k in 'NESW') + b['ar']*Rse*b['Ur']*Af*s['H'].values \
          - Rse*b['Ur']*Af*hr*dTer - 0.5*Rse*b['Uw']*b['Aw_opq']*hr*dTer
    Qsol = Qwin + Qop
    lt = (idx + pd.Timedelta(hours=utc)).hour; night = (lt>=20)|(lt<8)
    Qint = np.where(power_on, 5.0, 2.0)*Af + 2*75.0
    Ti=np.empty(n); Ts=np.empty(n); Tm=np.empty(n); Qc=np.zeros(n); ach=np.empty(n); tm = 26.0
    for k in range(n):
        a = b['ach']
        if b['nv'] and night[k] and (k==0 or Te[k] < Ti[k-1]-1.0): a = 5.0
        ach[k]=a; Hve = rho_c*V*a/3600.
        Pia = 0.5*Qint[k]; Pm = Am/Atot*(0.5*Qint[k]+Qsol[k]); Pst=(1-Am/Atot-Htr_w/(9.1*Atot))*(0.5*Qint[k]+Qsol[k])
        def solve(Phc):
            H1 = 1/(1/Hve + 1/Htr_is); H2 = H1 + Htr_w; H3 = 1/(1/H2 + 1/Htr_ms)
            Pmtot = Pm + Htr_em*Te[k] + H3*(Pst + Htr_w*Te[k] + H1*((Pia+Phc)/Hve + Te[k]))/H2
            ts = (Htr_ms*tm + Pst + Htr_w*Te[k] + H1*(Te[k] + (Pia+Phc)/Hve))/(Htr_ms + Htr_w + H1)
            ta = (Htr_is*ts + Hve*Te[k] + Pia + Phc)/(Htr_is + Hve)
            return ta, ts, Pmtot, H3
        ta, ts, Pmtot, H3 = solve(0.0); phc = 0.0
        if power_on[k] and ta > 24.0:
            ta10,_,_,_ = solve(-10.0); phc = -10.0*(ta-24.0)/(ta-ta10); ta, ts, Pmtot, H3 = solve(phc)
        Ti[k]=ta; Ts[k]=ts; Tm[k]=tm; Qc[k]=phc
        tm = tm + dt/Cm*(Pmtot - (H3+Htr_em)*tm)
    def psat(T): return 610.94*np.exp(17.625*T/(T+243.04))
    pv = w['RH'].values/100*psat(Te); RHi = np.clip(100*pv/psat(Ti),5,100); To = 0.5*Ti + 0.5*Ts
    return pd.DataFrame(dict(Te=Te,Ti=Ti,Ts=Ts,To=To,Tm=Tm,RHi=RHi,Qc=Qc,ach=ach,GHI=s['H'].values), index=idx)
