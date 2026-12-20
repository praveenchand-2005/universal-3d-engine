const { spawnSync } = require('child_process');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { resolvePipeline } = require('./router');

const PYTHON = process.env.PYTHON_BIN || 'python3';
const EXT = process.platform === 'win32' ? '.exe' : '';
const ROOT = path.resolve(__dirname, '..');

const STAGE_RUNNERS = {
  '08_registration_fusion': { type: 'cpp', bin: path.join(ROOT, 'native', 'build', `stage08_fusion${EXT}`) },
  '11_mesh_optimization':   { type: 'cpp', bin: path.join(ROOT, 'native', 'build', `stage11_optimize${EXT}`) }
};

function runCmd(cmd, args) {
  const res = spawnSync(cmd, args, { stdio: 'inherit' });
  return res.status === 0;
}

function executeStage(stageName, jobDir) {
  const stageDir = path.join(ROOT, 'stages', stageName);
  const runner = STAGE_RUNNERS[stageName];
  const testScript = path.join(stageDir, 'test_stage.py');

  console.log(`\n=== [${stageName}] Running (${runner ? runner.type.toUpperCase() : 'PYTHON'}) ===`);
  let ok = false;
  if (runner && runner.type === 'cpp') {
    if (!fs.existsSync(runner.bin)) {
      throw new Error(`Missing compiled C++ binary: ${runner.bin}. Run: cmake -S native/cpp_geom -B native/build && cmake --build native/build --config Release`);
    }
    ok = runCmd(runner.bin, ['--job-dir', jobDir]);
  } else {
    ok = runCmd(PYTHON, [path.join(stageDir, 'run.py'), '--job-dir', jobDir]);
  }
  if (!ok) throw new Error(`Stage execution failed: ${stageName}`);

  console.log(`--- [${stageName}] Validating ---`);
  if (!runCmd(PYTHON, [testScript, '--job-dir', jobDir])) {
    throw new Error(`Acceptance test FAILED: ${stageName}. Check ${jobDir}/reports/`);
  }
  console.log(`✓ [${stageName}] PASSED`);
}

function runPipeline(inputPaths, maxStage = 12) {
  const jobId = `job_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`;
  const jobDir = path.join(ROOT, 'jobs', jobId);
  fs.mkdirSync(path.join(jobDir, 'reports'), { recursive: true });

  const manifest = {
    job_id: jobId,
    created_at: new Date().toISOString(),
    raw_inputs: inputPaths.map(p => path.resolve(p)),
    input_path: null,
    geometry_source: null,
    stages: {}
  };
  fs.writeFileSync(path.join(jobDir, 'manifest.json'), JSON.stringify(manifest, null, 2));

  executeStage('01_input_validation', jobDir);
  const updated = JSON.parse(fs.readFileSync(path.join(jobDir, 'manifest.json'), 'utf8'));
  const stages = resolvePipeline(updated.input_path, maxStage);

  for (const stage of stages.slice(1)) {
    executeStage(stage, jobDir);
  }
  console.log(`\nPipeline finished through Stage ${maxStage}. Artifacts: ${jobDir}`);
  return jobDir;
}

if (require.main === module) {
  const args = process.argv.slice(2);
  let maxStage = 12;
  const idx = args.indexOf('--max-stage');
  if (idx !== -1) {
    maxStage = parseInt(args[idx + 1], 10);
    args.splice(idx, 2);
  }
  if (!args.length) {
    console.error('Usage: node orchestrator/pipeline.js [--max-stage 12] <input1> [input2 ...]');
    process.exit(1);
  }
  runPipeline(args, maxStage);
}
