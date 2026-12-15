"""Executable probes of the actual count comparator and two-group/BH counterexamples."""
from inputs import *
import sys,itertools
sys.path.insert(0,str(SRC/'scripts'))
from count_scores import member_counts
def probe(numbers):
    return member_counts([{('a','x'):(True,('NUM',x))} for x in numbers])[0][0]
def cats(values):
    return {('a',str(i)):(True,('CAT',v)) for i,v in enumerate(values)}
q=.1
p_events=[([q/2,1],q/2),([1,q/2],q/2),([q,q],q/2),([1,1],1-1.5*q)]
out=dict(reference_order_example={str(x):probe(x) for x in [(100,100.4,100.8),(100,100.8,100.4)]},
    incompatible_reference_count=member_counts([cats('01'),cats('00'),cats('11')])[0][0],
    disagreeing_reference_count=member_counts([cats('C'),cats('A'),cats('B')])[0][0],
    all_unknown_count=member_counts([{}, {}, {}])[0],BH_all_null_FDR=sum(w for p,w in p_events if min(p)<=q/2 or max(p)<=q))
save('counterexamples.json',out)
