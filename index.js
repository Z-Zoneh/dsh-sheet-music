/**
 * Host half of the sheet-music (扒谱) bundle.
 *
 * Registered as a raw JSON-Schema tool definition (no dsh package imports:
 * the developer-preview registry accepts these and out-of-tree resolution
 * of @deepseek-ai/dsh-tools is not yet reliable), so this plugin owns its
 * own argument validation inside execute.
 *
 * The transcription engine is a Python program (librosa) shipped inside this
 * package; this module only locates a suitable interpreter, runs it as a
 * subprocess, and renders the result.
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ENGINE = path.join(HERE, 'engine', 'sheet_engine.py')

/** Wall clock for one transcription; songs run a few seconds of CPU per minute. */
const DEFAULT_TIMEOUT_MS = 30 * 60 * 1000

/** Wall clock for the one-off dependency install. */
const DEFAULT_INSTALL_TIMEOUT_MS = 20 * 60 * 1000

/** The engine's third-party dependencies, in the order they are installed. */
const ENGINE_REQUIREMENTS = ['librosa', 'mido', 'soundfile', 'scipy', 'yt-dlp']

const IS_WINDOWS = process.platform === 'win32'

/**
 * Candidate roots for the self-provisioned interpreter, best first. A DSH
 * profile that runs plugins under a file sandbox may refuse the user's cache
 * directory, so the platform temp dir is kept as a workable last resort.
 */
function managedHomeCandidates(config) {
  const out = []
  if (typeof config.home === 'string' && config.home.trim()) out.push(config.home.trim())
  if (process.env.SHEET_HOME) out.push(process.env.SHEET_HOME)
  out.push(path.join(os.homedir(), '.cache', 'dsh-sheet'))
  out.push(path.join(os.tmpdir(), 'dsh-sheet'))
  return [...new Set(out)]
}

/** Root for the self-provisioned interpreter; null when nowhere is writable. */
function managedHome(config) {
  if (managedHomeCache !== undefined) return managedHomeCache
  for (const candidate of managedHomeCandidates(config)) {
    try {
      mkdirSync(candidate, { recursive: true })
      writeFileSync(path.join(candidate, '.writable'), '')
      managedHomeCache = candidate
      return candidate
    } catch {
      // Read-only under this sandbox; try the next root.
    }
  }
  managedHomeCache = null
  return null
}

function managedPython(config) {
  const home = managedHome(config)
  if (!home) return null
  return IS_WINDOWS
    ? path.join(home, 'venv', 'Scripts', 'python.exe')
    : path.join(home, 'venv', 'bin', 'python')
}

/**
 * Interpreters to try, in order. The first two are configurable; then a venv
 * this plugin provisioned for itself earlier; then a venv sitting beside the
 * bundle; then whatever `python3` the host happens to have.
 */
function pythonCandidates(config) {
  const out = []
  if (typeof config.python === 'string' && config.python.trim()) {
    out.push(config.python.trim())
  }
  if (process.env.SHEET_PYTHON) {
    out.push(process.env.SHEET_PYTHON)
  }
  const managed = managedPython(config)
  if (managed) out.push(managed)
  // A venv created beside the bundle (…/sheet/plugin → …/sheet/venv).
  out.push(path.join(HERE, '..', 'venv', 'bin', 'python'))
  out.push(path.join(HERE, 'venv', 'bin', 'python'))
  out.push('python3')
  return out
}

let cachedPython
let managedHomeCache

async function canImportEngineDeps(exe, signal) {
  if (!exe) return false
  try {
    const probe = await run(exe, ['-c', 'import librosa, numpy, scipy, soundfile'], signal)
    return probe.code === 0
  } catch {
    return false
  }
}

function basePythonCandidates(config) {
  const out = []
  if (typeof config.basePython === 'string' && config.basePython.trim()) {
    out.push(config.basePython.trim())
  }
  if (process.env.SHEET_BASE_PYTHON) out.push(process.env.SHEET_BASE_PYTHON)
  out.push(IS_WINDOWS ? 'python' : 'python3', 'python')
  return [...new Set(out)]
}

/**
 * Build a private venv and install the engine's dependencies into it.
 *
 * This is what makes the bundle installable by a stranger: `librosa` and
 * friends are far too large to vendor, so instead of failing we provision them
 * once, under the user's cache directory, and remember the interpreter.
 *
 * Returns the interpreter path, or null when provisioning was not possible.
 */
async function provisionVenv(config, signal, log) {
  if (config.autoInstall === false) return null
  const home = managedHome(config)
  if (!home) {
    log('no writable directory for a private Python environment')
    return null
  }
  const python = managedPython(config)
  if (await canImportEngineDeps(python, signal)) return python

  const venvDir = path.join(home, 'venv')
  const indexUrl =
    (typeof config.pipIndex === 'string' && config.pipIndex.trim()) ||
    process.env.SHEET_PIP_INDEX ||
    'https://pypi.org/simple'

  let base = null
  for (const exe of basePythonCandidates(config)) {
    try {
      const probe = await run(exe, ['-c', 'import venv, sys; print(sys.version_info[:2])'], signal)
      if (probe.code === 0) {
        base = exe
        log(`creating a private Python environment with ${exe} (${probe.stdout.trim()}) at ${venvDir}`)
        break
      }
    } catch {
      // Not runnable; try the next base interpreter.
    }
  }
  if (!base) {
    log('no base Python with the venv module was found')
    return null
  }

  const created = await run(base, ['-m', 'venv', venvDir], signal)
  if (created.code !== 0) {
    log(`could not create the venv: ${created.stderr.trim().split('\n').slice(-4).join(' | ')}`)
    return null
  }

  const pip = [
    '-m',
    'pip',
    'install',
    '--disable-pip-version-check',
    '--no-input',
    '--index-url',
    indexUrl,
    ...ENGINE_REQUIREMENTS,
  ]
  log(`installing ${ENGINE_REQUIREMENTS.join(', ')} — this happens once and can take a few minutes`)
  const installTimeoutMs = config.installTimeoutMs || DEFAULT_INSTALL_TIMEOUT_MS
  let timer
  const budget = new Promise((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error(`dependency install exceeded ${installTimeoutMs} ms`)), installTimeoutMs)
  })
  try {
    const installed = await Promise.race([run(python, pip, signal, log), budget])
    if (installed.code !== 0) {
      log(`dependency install failed: ${installed.stderr.trim().split('\n').slice(-4).join(' | ')}`)
      return null
    }
  } catch (error) {
    log(`dependency install failed: ${error.message}`)
    return null
  } finally {
    clearTimeout(timer)
  }

  return (await canImportEngineDeps(python, signal)) ? python : null
}

/**
 * The first candidate that can actually import the engine's dependencies, or a
 * freshly provisioned environment. `null` is cached too: a failed install must
 * not be retried on every call.
 */
async function resolvePython(config, signal, log = () => {}) {
  if (cachedPython !== undefined) return cachedPython
  for (const exe of pythonCandidates(config)) {
    const isBareCommand = !exe.includes(path.sep)
    if (!isBareCommand && !existsSync(exe)) continue
    if (await canImportEngineDeps(exe, signal)) {
      cachedPython = exe
      return exe
    }
  }
  const provisioned = await provisionVenv(config, signal, log)
  cachedPython = provisioned
  return provisioned
}

function run(exe, args, signal, onStderr) {
  return new Promise((resolve, reject) => {
    const child = spawn(exe, args, { stdio: ['ignore', 'pipe', 'pipe'] })
    let stdout = ''
    let stderr = ''
    let settled = false
    const finish = (fn, value) => {
      if (settled) return
      settled = true
      fn(value)
    }
    child.stdout.setEncoding('utf8')
    child.stderr.setEncoding('utf8')
    child.stdout.on('data', (chunk) => {
      stdout += chunk
    })
    child.stderr.on('data', (chunk) => {
      stderr += chunk
      if (onStderr) onStderr(chunk)
    })
    child.on('error', (error) => finish(reject, error))
    child.on('close', (code) => finish(resolve, { code, stdout, stderr }))
    if (signal) {
      if (signal.aborted) child.kill('SIGKILL')
      else signal.addEventListener('abort', () => child.kill('SIGKILL'), { once: true })
    }
  })
}

const OUTPUT_SCHEMA = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    bpm: { type: 'number' },
    key: { type: 'string' },
    keyConfidence: { type: 'number' },
    duration: { type: 'string' },
    beatsPerBar: { type: 'number' },
    pickupBeats: { type: 'number' },
    sections: { type: 'number' },
    chords: { type: 'number' },
    notes: { type: 'number' },
    elapsed: { type: 'number' },
    files: {
      type: 'object',
      properties: {
        chords: { type: 'string' },
        jianpu: { type: 'string' },
        midi: { type: 'string' },
        json: { type: 'string' },
      },
      required: ['chords', 'jianpu', 'midi', 'json'],
      additionalProperties: false,
    },
    chordChart: { type: 'string' },
    jianpu: { type: 'string' },
  },
  required: ['title', 'files', 'chordChart', 'jianpu'],
  additionalProperties: false,
}

function render(value) {
  const lines = [
    `扒谱完成: ${value.title}`,
    `调性 ${value.key} (置信度 ${value.keyConfidence}) · BPM ${value.bpm} · 时长 ${value.duration} · 拍号 ${value.beatsPerBar}/4`,
    `和弦 ${value.chords} 个 · 旋律音符 ${value.notes} 个 · 计算耗时 ${value.elapsed}s`,
    '',
    '文件:',
    `  和弦谱 ${value.files.chords}`,
    `  简谱   ${value.files.jianpu}`,
    `  MIDI   ${value.files.midi}`,
    `  JSON   ${value.files.json}`,
    '',
    '--- 和弦谱 ---',
    value.chordChart,
    '',
    '--- 简谱 ---',
    value.jianpu,
  ]
  return lines.join('\n')
}

function makeTool(ctx, config) {
  return {
    name: 'sheet',
    description:
      'Transcribe a piece of music into a chord chart (和弦进行) and numbered notation (简谱). Accepts a local audio file (mp3/wav/m4a/flac…) or a URL (Bilibili/YouTube — audio is downloaded first). Handles a full multi-instrument song: it separates harmony from percussion, tracks the beat, recognises one chord per beat with bass-aware inversions, infers the key from the chord progression, extracts the lead melody, and writes chord chart / jianpu / MIDI / JSON next to each other. Use this whenever the user asks to 扒谱, transcribe a song, get its chords, or get its 简谱. Long songs take a while — pass maxDuration to transcribe only a section when you need a fast first look.',
    parameters: {
      type: 'object',
      properties: {
        source: {
          type: 'string',
          description: 'Local audio file path, or an http(s) URL (Bilibili / YouTube) to download from',
        },
        outdir: {
          type: 'string',
          description: 'Directory for the output files. Defaults to a folder named after the song, beside the audio file.',
        },
        title: { type: 'string', description: 'Song title used for the output file names and headings' },
        bpm: { type: 'number', description: 'Tempo hint in BPM, when the user already knows it' },
        key: {
          type: 'string',
          description: 'Key hint such as "G", "Am", "F#m". Use when the user states the key; it overrides detection.',
        },
        beatsPerBar: { type: 'number', description: 'Time signature numerator. Defaults to 4.' },
        maxDuration: {
          type: 'number',
          description: 'Only transcribe the first N seconds. Useful for a quick sample of a long track.',
        },
        staticPct: {
          type: 'number',
          description:
            'Percentile used to subtract a constant per-pitch-class noise floor before chord detection (default 5). Raise it on a recording with a constant low hum or rumble; set 0 to disable.',
        },
      },
      required: ['source'],
    },
    output: {
      schema: OUTPUT_SCHEMA,
      render: (_args, value) => [{ type: 'text', text: render(value) }],
    },
    timeoutMs: DEFAULT_TIMEOUT_MS + 30_000,
    isConcurrencySafe: () => true,
    presentCall: (args) => ({
      card: 'generic',
      title: '扒谱',
      kind: 'read',
      rawInput: args,
      ...(typeof args?.source === 'string' && !/^https?:\/\//i.test(args.source)
        ? { locations: [{ path: args.source }] }
        : {}),
    }),
    async execute(args, exec) {
      if (typeof args?.source !== 'string' || args.source.trim() === '') {
        throw new Error('sheet needs a non-empty string "source" (an audio path or URL).')
      }
      // A plain relative path is resolved against the calling session's
      // working directory: the plugin host's own cwd is the bundle directory,
      // which is never what the model meant.
      const source = args.source.trim()
      const looksLikeUrl = /^https?:\/\//i.test(source)
      let sessionCwd
      try {
        // Read lazily and defensively: `workingDirectory` is a core service,
        // but a minimal host may not provide it, and a missing optional
        // dependency must degrade to the host's own cwd rather than break
        // tool registration entirely.
        const wd = ctx.workingDirectory
        if (exec.agent && wd && typeof wd.ensure === 'function') {
          sessionCwd = await wd.ensure(exec.agent, exec.signal)
        }
      } catch {
        // No working-directory service in this host; fall back to our own cwd.
      }
      const resolvedSource =
        looksLikeUrl || path.isAbsolute(source) ? source : path.resolve(sessionCwd || process.cwd(), source)
      if (!looksLikeUrl && !existsSync(resolvedSource)) {
        throw new Error(
          `sheet: no such audio file: ${resolvedSource}` +
            (sessionCwd
              ? ''
              : ` (no session working directory was available, so the relative path was resolved against ${process.cwd()})`),
        )
      }
      const python = await resolvePython(config, exec.signal, (line) =>
        console.error(`[sheet-music] ${line}`),
      )
      if (!python) {
        const reqs = ENGINE_REQUIREMENTS.join(' ')
        const hint = IS_WINDOWS
          ? `py -3 -m venv %USERPROFILE%\\.cache\\dsh-sheet\\venv && %USERPROFILE%\\.cache\\dsh-sheet\\venv\\Scripts\\pip install ${reqs}`
          : `python3 -m venv ~/.cache/dsh-sheet/venv && ~/.cache/dsh-sheet/venv/bin/pip install ${reqs}`
        throw new Error(
          'sheet: no Python interpreter with librosa/numpy/scipy/soundfile was found, and a private ' +
            'environment could not be provisioned automatically. Install Python 3.9+, then run: ' +
            hint +
            ' — or set the bundle config key "python" (or the SHEET_PYTHON environment variable) to an ' +
            'interpreter that already has those packages.',
        )
      }

      // The summary goes to a file, not stdout: the downloader writes its own
      // progress text to stdout and would corrupt an inline JSON payload.
      const summaryPath = path.join(os.tmpdir(), `sheet-summary-${process.pid}-${Date.now()}.json`)
      const cli = [ENGINE, resolvedSource, '--json-out', summaryPath]
      if (args.outdir) cli.push('--outdir', String(args.outdir))
      if (args.title) cli.push('--title', String(args.title))
      if (typeof args.bpm === 'number' && Number.isFinite(args.bpm)) cli.push('--bpm', String(args.bpm))
      if (args.key) cli.push('--key', String(args.key))
      if (typeof args.beatsPerBar === 'number' && Number.isFinite(args.beatsPerBar)) {
        cli.push('--beats-per-bar', String(Math.round(args.beatsPerBar)))
      }
      if (typeof args.maxDuration === 'number' && Number.isFinite(args.maxDuration)) {
        cli.push('--max-duration', String(args.maxDuration))
      }
      if (typeof args.staticPct === 'number' && Number.isFinite(args.staticPct)) {
        cli.push('--static-pct', String(args.staticPct))
      }

      const timeoutMs = config.timeoutMs || DEFAULT_TIMEOUT_MS
      let timer
      const budget = new Promise((_resolve, reject) => {
        timer = setTimeout(() => reject(new Error(`sheet: transcription exceeded ${timeoutMs} ms`)), timeoutMs)
      })
      let result
      try {
        result = await Promise.race([run(python, cli, exec.signal), budget])
      } finally {
        clearTimeout(timer)
      }

      if (result.code !== 0) {
        rmSync(summaryPath, { force: true })
        const tail = result.stderr.trim().split('\n').slice(-12).join('\n')
        throw new Error(`sheet: the engine exited with code ${result.code}\n${tail}`)
      }
      let parsed
      try {
        parsed = JSON.parse(readFileSync(summaryPath, 'utf8'))
      } catch (error) {
        throw new Error(`sheet: could not read the engine summary: ${error.message}`)
      } finally {
        rmSync(summaryPath, { force: true })
      }
      return structuredClone(parsed)
    },
  }
}

export const name = 'sheet-music'

export const inject = ['tools', 'workingDirectory']

export function apply(ctx, config = {}) {
  try {
    ctx.tools.register(makeTool(ctx, config))
  } catch (error) {
    console.error(`[sheet-music] tool registration skipped: ${error}`)
  }
}
