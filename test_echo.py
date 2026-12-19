import json
from pathlib import Path
import re
import unittest
import numpy as np
from echoes import matrix, compile_qasm, infer, layer, RES, N
from echoes.cli import plan
from analyze import match
from study import acquire, truth


def execute(qasm):
    # Two-qubit gate interpreter, independent of the Pauli propagation code
    psi = np.array([1.,0.,0.,0.],complex)
    for line in qasm.splitlines()[4:-1]:
        gate = line.split()[0]
        q = list(map(int,re.findall(r'\[(\d+)\]',line)))
        if gate=='cx':
            a = 2 if q[0]==0 else 1
            psi[[a,3]]=psi[[3,a]]
            continue
        if gate.startswith('rz'):
            angle = float(gate[3:-1])
            g = np.diag(np.exp(np.array([-1j,1j])*angle/2))
        else:
            g = dict(x=[[0,1],[1,0]],h=np.array([[1,1],[1,-1]])/np.sqrt(2),
                     s=np.diag([1,1j]),sdg=np.diag([1,-1j]))[gate]
        psi = (np.kron(g,np.eye(2)) if q[0]==0 else np.kron(np.eye(2),g))@psi
    return psi


class Check(unittest.TestCase):
    def test_compiler(self):
        for order in (1,2,4):
            gs = layer(dict(YX=.33,ZY=-.4,IX=.21),2,order)*4
            q = compile_qasm('-1','XY',gs)
            psi = np.array([0,1,0,-1])/np.sqrt(2)
            for p,a in gs:
                psi = np.cos(a)*psi-1j*np.sin(a)*matrix(p)@psi
            self.assertAlmostEqual(float(abs(execute(q))**2@[1,-1,-1,1]),
                                   float(np.vdot(psi,matrix('XY')@psi).real))

    def test_replay(self):
        for name in ['example','stationary']:
            spec,counts = [json.loads(Path(name+x+'.json').read_text()) for x in ['','-counts']]
            out = plan(spec,counts)
            self.assertEqual(out['action'],'stop')
            if name=='example':
                self.assertAlmostEqual(out['lines'][0]['gap'],.71994831645)
                self.assertEqual(out['history'],['pilot','change'])
            else:
                self.assertTrue(out['unresolved'] and not out['lines'])
            del counts['1/1/47']
            self.assertEqual(len(plan(spec,counts)['requests']),1)
            counts['0/0/0'] = [-1,5]
            with self.assertRaises(ValueError):
                plan(spec,counts)

    def test_guards(self):
        spec = json.loads(Path('example.json').read_text())
        spec.update(unit='cx',budget=4512)
        jobs = plan(spec,{})['requests']
        self.assertEqual(sum(j['shots']*j['qasm'].count('cx ') for j in jobs),4512)
        spec['budget'] -= 1
        self.assertEqual(plan(spec,{})['action'],'stop')

    def test_edge(self):
        self.assertIn(.1,truth(dict(XI=1.,IX=.45,XX=.5))[0])
        z = np.cos(.1*np.arange(N)/2)[None,:]
        self.assertFalse(any(abs(p['gap']-.1)<=.13 for p in infer({1:z})['lines']))
        self.assertEqual(sum(b for a,b,d in match([(1,1),(1.01,1)],[1.])),1)

    def test_pai(self):
        if not Path('kernel.so').exists():
            self.skipTest('optional simulation kernel')
        for p in ['pai','shadow']:
            b = acquire(4,0,p,'shots')[0]
            self.assertTrue(np.isfinite(b['s']).all())
            self.assertTrue((np.asarray(b['s'])[:,0]>=0).all())
            if p=='shadow':
                self.assertTrue((np.asarray(b['s'])>=0).all())
                self.assertEqual(b['depth'],376)


if __name__=='__main__':
    unittest.main()
