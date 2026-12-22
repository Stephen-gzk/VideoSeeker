"""Exercise the real shell wrappers while replacing only the GPU executable."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class LauncherTests(unittest.TestCase):
    def test_numerical_and_credit_settings(self):
        for size, dtype in [('9b', 'fp32'), ('35b', 'bfloat16')]:
            with self.subTest(size=size), tempfile.TemporaryDirectory() as d:
                temp = Path(d)
                stub = temp / 'python3'
                stub.write_text('''#!/usr/bin/env python
import json, os, sys
from pathlib import Path
keys = ['XV_IGPO_TURN_FILTER', 'XV_IGPO_NOTE_GATE', 'XV_IGPO_IG_CREDIT', 'XV_IGPO_TF_PREFIX']
Path(os.environ['LAUNCH_CAPTURE']).write_text(json.dumps({'args': sys.argv[1:], 'env': {k: os.environ[k] for k in keys}}))
''')
                stub.chmod(0o755)
                capture = temp / 'capture.json'
                env = dict(os.environ, PATH=str(temp) + os.pathsep + os.environ['PATH'], LAUNCH_CAPTURE=str(capture))
                for key in ['ACTOR_MODEL_DTYPE', 'ROLLOUT_N', 'XV_SMOKE']:
                    env.pop(key, None)
                subprocess.run(['bash', str(ROOT / f'rl/{size}/launch.sh')], cwd=temp, env=env, check=True, capture_output=True)
                result = json.loads(capture.read_text())
                args = result['args']
                self.assertIn('actor_rollout_ref.actor.fsdp_config.model_dtype=' + dtype, args)
                self.assertIn('actor_rollout_ref.rollout.n=8', args)
                self.assertIn('algorithm.adv_estimator=igpo', args)
                self.assertIn('actor_rollout_ref.actor.kl_loss_coef=0.001', args)
                self.assertEqual(result['env'], {'XV_IGPO_TURN_FILTER': 'note_only', 'XV_IGPO_NOTE_GATE': 'seen', 'XV_IGPO_IG_CREDIT': 'return', 'XV_IGPO_TF_PREFIX': '</think>\n\n<answer>\n'})
                if size == '35b':
                    self.assertIn('actor_rollout_ref.actor.optim.optimizer=_AdamW', args)
                    self.assertIn('actor_rollout_ref.actor.optim.override_optimizer_config={bf16_stochastic_round:true}', args)
