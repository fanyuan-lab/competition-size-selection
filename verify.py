from pathlib import Path
import sys
import numpy as np
from finite_sampling import scan
sys.path.insert(0,str(Path(__file__).resolve().parent/"longitudinal_revision"))
from fixation import exact_fixation
data=scan(48,.08)
for population, expected in [(0,38),(100,59)]:
    rows=data[data[:,0]==population]
    crossing=int(rows[rows[:,2]>0,1][0])
    assert crossing==expected,(population,crossing)
    print("First positive recruitment bias",population,crossing)
curves,residuals=exact_fixation(1000,1,61)
delta=curves["M"]-curves["SS"]
assert delta[233]<0<delta[234]
print("Fixation differences at counts 233 and 234",delta[233:235])
