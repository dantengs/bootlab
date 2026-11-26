"""Distributed resource changes must not round the physical request."""
import json
import os
from pathlib import Path
import sys
import tempfile
import hashlib
import unittest
from dataclasses import replace
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bootlab import execute,pmp,inputs,skydive,pmp_transport


class Distributed(unittest.TestCase):
    def test_smt_siblings_are_not_extra_physical_cores(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for cpu,core in ((0,0),(1,1),(256,0),(257,1)):
                path=root/f'cpu{cpu}/topology'
                path.mkdir(parents=True)
                (path/'physical_package_id').write_text('0')
                (path/'core_id').write_text(str(core))
            self.assertEqual(pmp_transport.physical_core_count({0,1,256,257},root),2)

    def test_wrong_physical_budget_stops_before_numerical_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            context=Path(directory)/'context.json'
            with mock.patch.object(sys,'argv',['transport','--inside','4',str(context),'/generator','worker']), \
                 mock.patch.object(os,'sched_getaffinity',return_value={0,1,256,257}), \
                 mock.patch.object(pmp_transport,'physical_core_count',return_value=2), \
                 mock.patch.object(pmp_transport.socket,'gethostname',return_value='h-2'), \
                 mock.patch.object(os,'execvp') as launch:
                with self.assertRaises(SystemExit):pmp_transport.main()
                launch.assert_not_called()
            evidence=json.loads((Path(directory)/'affinity-h-2.json').read_text())
            self.assertFalse(evidence['ok'])
            self.assertEqual(evidence['actual_physical_cores'],2)

    def test_fixed_coordinates_are_part_of_recovery_identity(self):
        problem=inputs.load(ROOT/'examples/ising/run.toml')
        x={'deltaSig':'0.518','deltaEps':'1.4','theta':'0.956'}
        def identity():return skydive.solve_identity(problem,Path('/run/checkpoint'),[],1,x,{},None)['inputs']
        opts={k:v for k,v in problem.run['skydive'].items() if k not in ('max_steps','keep_checkpoints')}
        old=[problem.model,problem.spectrum,problem.objective,problem.numerics,opts,
             problem.run.get('solver',{}),problem.run.get('dynamical',{})]
        self.assertEqual(identity(),hashlib.sha256(json.dumps(old,sort_keys=True,default=str).encode()).hexdigest())
        problem.fixed_coords={'deltaSig':'0.518'}
        first=identity()
        problem.fixed_coords={'deltaSig':'0.519'}
        self.assertNotEqual(first,identity())
        self.assertEqual(problem.full_point({'deltaEps':'1.4'})['deltaSig'],'0.519')

    def test_exact_request_and_minimal_context(self):
        site=replace(execute.load_site('lab',ROOT/'tests/fixtures'),
            generator_distribution={'program':'/opt/generator-distributed','cores_per_node':64})
        node=execute.Node('h-1','amd1',128,200000,hosts=['h-1','h-2'],shared=True)
        problem=inputs.load(ROOT/'examples/ising/run.toml')
        exact='0.5181489000000000000000000000000000000000000000001'
        with tempfile.TemporaryDirectory() as d:
            req=pmp.write_request(problem,Path('/model.json'),
                {'c':dict(deltaSig=exact,deltaEps='1.4',theta='0.956')},Path(d)/'pmp',Path(d)/'blocks',128)
            before=req.read_text()
            with mock.patch.dict(os.environ,{'SLURM_JOB_ID':'123','SLURM_TEST_UNUSED':'not copied'}), \
                 mock.patch.object(execute,'launch'), mock.patch.object(pmp,'wait_generator',return_value=1):
                pmp.generate(site,node,req,Path(d)/'log')
            self.assertEqual(req.read_text(),before.replace('"cores": 128','"cores": 64'))
            self.assertIn(exact,req.read_text())
            env=json.loads(req.with_name('distributed-context.json').read_text())['env']
            self.assertNotIn('SLURM_TEST_UNUSED',env)
            self.assertEqual(env['SLURM_NTASKS_PER_NODE'],'64')

    def test_rejects_unshared_worker_inputs(self):
        site=replace(execute.load_site('lab',ROOT/'tests/fixtures'),
            generator_distribution={'program':'/opt/generator-distributed'})
        node=execute.Node('h-1','amd1',128,200000,hosts=['h-1','h-2'])
        with self.assertRaises(execute.StepFailed):
            pmp.generate(site,node,Path('/request'),Path('/log'))

    def test_load_site_expands_site_in_generator_distribution_known_hosts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cluster_dir = root / "sites" / "lab"
            cluster_dir.mkdir(parents=True)
            (cluster_dir / "known_hosts").write_text("h-1 ssh-ed25519 AAAA\n")
            site_dir = root / "sites" / "dist64"
            site_dir.mkdir(parents=True)
            (site_dir / "site.toml").write_text(
                'sif = "/opt/bootlab.sif"\n'
                'binds = ["/work"]\n'
                'generator = "/opt/bootlab/bin/generator"\n'
                'scratch = "shared"\n'
                'pmp2sdp = "pmp2sdp_3.0sky"\n'
                'dynamical_sdp = "dynamical_sdp_RV1B_3.0sky"\n'
                'driver_reserve_mb = 4096\n\n'
                '[generator_distribution]\n'
                'program = "/opt/bootlab/bin/generator-distributed"\n'
                'cores_per_node = 64\n'
                'known_hosts = "{site}/../lab/known_hosts"\n'
            )
            site = execute.load_site("dist64", root)
            kh = site.generator_distribution["known_hosts"]
            self.assertNotIn("{site}", kh)
            self.assertEqual(Path(kh).resolve(), (cluster_dir / "known_hosts").resolve())
            self.assertTrue(Path(kh).exists())


if __name__=='__main__':unittest.main()
