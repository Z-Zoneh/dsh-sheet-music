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

/**
 * The engine's third-party dependencies, in the order they are installed.
 *
 * `av` (PyAV) is not optional: `soundfile` cannot open the compressed formats
 * people actually throw at this tool (`m4a`/`m4s`/`mp3` raise LibsndfileError),
 * and the engine's decoder falls back to PyAV for exactly those. Leaving it out
 * made the plugin install cleanly and then fail on the first real request.
 */
const ENGINE_REQUIREMENTS = ['librosa', 'mido', 'soundfile', 'scipy', 'av', 'yt-dlp']

/** What a usable interpreter must be able to import. */
const ENGINE_IMPORT_PROBE = 'import av, librosa, numpy, scipy, soundfile'

/** The canonical package index, tried first when the user pins nothing. */
const DEFAULT_INDEX_URL = 'https://pypi.org/simple'

/**
 * Mirrors to fall back on. `pypi.org` is the right default for most machines,
 * but from some networks (mainland China especially) it is slow enough that a
 * full install cannot finish inside any sane budget — measured at ~117s to
 * fetch a single wheel where the Tsinghua mirror took 2s. Pinning only the
 * canonical index therefore turns a working network into "the plugin is
 * broken", so we measure instead of assuming.
 */
const FALLBACK_INDEX_URLS = [
  'https://pypi.tuna.tsinghua.edu.cn/simple',
  'https://mirrors.aliyun.com/pypi/simple',
]

/**
 * The package a speed probe downloads. It must be a LARGE wheel, because the
 * failure this guards against only shows up under real transfer size: measured
 * on the network that motivated this code, a tiny pure-Python wheel (`mido`)
 * came back in 2.8s from pypi.org versus 0.6s from the Tsinghua mirror — both
 * "fine" — while a NumPy wheel took 74.9s versus 1.4s. The engine's real
 * dependencies (numpy, scipy, numba, llvmlite) are all in NumPy's weight class,
 * so NumPy is what a probe has to measure.
 */
const INDEX_PROBE_PACKAGE = 'numpy'

/** Wall clock for deciding whether one index is reachable enough to use. */
const INDEX_PROBE_TIMEOUT_MS = 8000

/** A probe this fast settles the question; no need to measure the rest. */
const INDEX_PROBE_GOOD_MS = 5000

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
    const probe = await run(exe, ['-c', ENGINE_IMPORT_PROBE], signal)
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
 * Time one `pip download` against an index, used only as a reachability and
 * speed probe. Returns the elapsed milliseconds, or null when it failed or
 * blew the probe budget.
 */
async function probeIndex(indexUrl, python, signal) {
  const started = Date.now()
  // A throwaway destination: the point is the round trip, not the wheel.
  const scratch = path.join(os.tmpdir(), `dsh-sheet-probe-${process.pid}`)
  // `run` only reaps its child when a signal aborts, and a probe that loses the
  // race is precisely the case we must not leave downloading, so the probe owns
  // a controller and aborts it on the way out.
  const ctl = new AbortController()
  const relay = () => ctl.abort()
  if (signal) {
    if (signal.aborted) ctl.abort()
    else signal.addEventListener('abort', relay, { once: true })
  }
  let timer
  const budget = new Promise((resolve) => {
    timer = setTimeout(() => {
      ctl.abort()
      resolve(null)
    }, INDEX_PROBE_TIMEOUT_MS)
  })
  try {
    mkdirSync(scratch, { recursive: true })
    const attempt = run(
      python,
      [
        '-m',
        'pip',
        'download',
        '--disable-pip-version-check',
        '--no-input',
        '--no-deps',
        // A cached wheel would answer from disk on every index and make them all
        // look equally fast, which is the opposite of what we are measuring.
        '--no-cache-dir',
        '--dest',
        scratch,
        '--index-url',
        indexUrl,
        INDEX_PROBE_PACKAGE,
      ],
      ctl.signal,
    )
    const result = await Promise.race([attempt, budget])
    if (result === null || result.code !== 0) return null
    return Date.now() - started
  } catch {
    return null
  } finally {
    clearTimeout(timer)
    ctl.abort()
    if (signal) signal.removeEventListener('abort', relay)
    try {
      rmSync(scratch, { recursive: true, force: true })
    } catch {
      // Best effort only.
    }
  }
}

/**
 * Choose the package index to install from, fastest reachable first.
 *
 * A pinned index (`config.pipIndex` / `SHEET_PIP_INDEX`) is honoured exactly as
 * given and never second-guessed. Otherwise the canonical index is measured
 * against the mirrors above and the quickest one wins, so a slow-but-technically
 * -reachable pypi.org cannot silently consume the entire install budget.
 */
async function chooseIndexUrl(config, python, signal, log) {
  const pinned =
    (typeof config.pipIndex === 'string' && config.pipIndex.trim()) || process.env.SHEET_PIP_INDEX || ''
  if (pinned) return pinned

  const candidates = [DEFAULT_INDEX_URL, ...FALLBACK_INDEX_URLS]
  let best = null
  for (const url of candidates) {
    const ms = await probeIndex(url, python, signal)
    if (ms === null) {
      log(`package index unreachable or too slow, skipping: ${url}`)
      continue
    }
    log(`package index reachable in ${(ms / 1000).toFixed(1)}s: ${url}`)
    if (best === null || ms < best.ms) best = { url, ms }
    if (ms <= INDEX_PROBE_GOOD_MS) break
  }
  if (best === null) return DEFAULT_INDEX_URL
  return best.url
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

  // A previous run may have died mid-install (slow index, killed process,
  // sleep) and left a half-populated environment behind. Its `python` exists,
  // so `venv` would be a no-op on top of it and the install below would
  // look like it succeeded while `av` or `librosa` stayed missing forever.
  if (existsSync(venvDir)) {
    log('discarding a previously interrupted environment')
    rmSync(venvDir, { recursive: true, force: true })
  }

  const created = await run(base, ['-m', 'venv', venvDir], signal)
  if (created.code !== 0) {
    log(`could not create the venv: ${created.stderr.trim().split('\n').slice(-4).join(' | ')}`)
    return null
  }

  const chosen = await chooseIndexUrl(config, python, signal, log)
  // The chosen index goes first; the others stay as fallbacks in case it was
  // merely the fastest of a bad bunch and still cannot finish the install.
  const indexUrls = [chosen, ...[DEFAULT_INDEX_URL, ...FALLBACK_INDEX_URLS].filter((url) => url !== chosen)]

  const pip = (indexUrl) => [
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
  const deadline = Date.now() + installTimeoutMs
  let lastError = null
  for (const [attempt, indexUrl] of indexUrls.entries()) {
    const remaining = deadline - Date.now()
    if (remaining <= 0) {
      lastError = `dependency install exceeded ${installTimeoutMs} ms`
      break
    }
    if (attempt > 0) log(`retrying the install from ${indexUrl}`)
    // Each attempt owns a controller so that losing the race kills its pip
    // process. Otherwise the next index would start installing into the same
    // venv while the previous install is still writing to it.
    const ctl = new AbortController()
    const relay = () => ctl.abort()
    if (signal) {
      if (signal.aborted) ctl.abort()
      else signal.addEventListener('abort', relay, { once: true })
    }
    let timer
    const budget = new Promise((_resolve, reject) => {
      timer = setTimeout(() => {
        ctl.abort()
        reject(new Error(`dependency install exceeded ${installTimeoutMs} ms`))
      }, remaining)
    })
    try {
      const installed = await Promise.race([run(python, pip(indexUrl), ctl.signal, log), budget])
      if (installed.code === 0) {
        lastError = null
        break
      }
      lastError = installed.stderr.trim().split('\n').slice(-4).join(' | ')
      log(`dependency install failed: ${lastError}`)
    } catch (error) {
      lastError = error.message
      log(`dependency install failed: ${error.message}`)
    } finally {
      clearTimeout(timer)
      ctl.abort()
      if (signal) signal.removeEventListener('abort', relay)
    }
    // Stop as soon as there is not enough time left to be worth starting again.
    if (deadline - Date.now() < 30_000) break
  }
  if (lastError !== null) return null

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
        form: { type: 'string' },
        appreciation: { type: 'string' },
      },
      required: ['chords', 'jianpu', 'midi', 'json'],
      additionalProperties: false,
    },
    chordChart: { type: 'string' },
    jianpu: { type: 'string' },
    form: {
      type: 'object',
      properties: {
        formString: { type: 'string' },
        formType: { type: 'string' },
        formBasis: { type: 'string' },
        sectionCount: { type: 'number' },
        cadences: { type: 'number' },
        cadenceList: { type: 'array', items: { type: 'string' } },
        motifs: { type: 'number' },
        borrowed: { type: 'number' },
        colorChordRatio: { type: 'number' },
        climax: { type: 'string' },
        contrast: { type: 'number' },
      },
      additionalProperties: true,
    },
    formText: { type: 'string' },
    appreciation: { type: 'string' },
  },
  required: ['title', 'files', 'chordChart', 'jianpu'],
  additionalProperties: false,
}

function render(value) {
  const files = value.files || {}
  const lines = [
    `扒谱完成: ${value.title}`,
    `调性 ${value.key} (置信度 ${value.keyConfidence}) · BPM ${value.bpm} · 时长 ${value.duration} · 拍号 ${value.beatsPerBar}/4`,
    `和弦 ${value.chords} 个 · 旋律音符 ${value.notes} 个 · 计算耗时 ${value.elapsed}s`,
  ]
  if (value.form) {
    const f = value.form
    const bits = []
    if (f.formString) bits.push(`曲式 ${f.formString}`)
    if (f.formType) bits.push(f.formType)
    if (typeof f.sectionCount === 'number') bits.push(`${f.sectionCount} 段`)
    if (bits.length) lines.push(`曲式分析: ${bits.join(' · ')}`)
  }
  lines.push(
    '',
    '文件:',
    `  和弦谱 ${files.chords}`,
    `  简谱   ${files.jianpu}`,
    `  MIDI   ${files.midi}`,
    `  JSON   ${files.json}`,
  )
  if (files.form) lines.push(`  曲式   ${files.form}`)
  if (files.appreciation) lines.push(`  鉴赏   ${files.appreciation}`)
  lines.push(
    '',
    '--- 和弦谱 ---',
    value.chordChart,
    '',
    '--- 简谱 ---',
    value.jianpu,
  )
  if (value.formText) lines.push('', '--- 曲式分析 ---', value.formText)
  if (value.appreciation) lines.push('', '--- 音乐鉴赏 ---', value.appreciation)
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
          description:
            'Directory for the output files. A relative path resolves against the session working directory. Defaults to a sheet_out folder beside the audio file, or in the session directory for a link.',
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
        maxSections: {
          type: 'number',
          description:
            'Upper bound on the number of form sections in the form analysis (default 12). Lower it for a coarse structural sketch, raise it for dense medleys.',
        },
      },
      required: ['source'],
    },
    output: {
      schema: OUTPUT_SCHEMA,
      render: (_args, value) => [{ type: 'text', text: render(value) }],
    },
    // The host applies this to the whole call, and a first call may have to
    // provision the Python environment first. Declaring only the transcription
    // budget would let the host kill a call that is still legitimately
    // installing — the cap has to cover every phase it encloses.
    timeoutMs:
      (config.installTimeoutMs || DEFAULT_INSTALL_TIMEOUT_MS) +
      (config.timeoutMs || DEFAULT_TIMEOUT_MS) +
      30_000,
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
      // `outdir` is a user-facing location just like `source`, so it needs the
      // same anchoring. Passing it through untouched made the engine resolve it
      // against the plugin's own cwd: the run "succeeded", but the files landed
      // somewhere the caller never asked for and the reported paths did not
      // exist in the session workspace.
      // A downloaded link has no "beside the audio file", so leaving the
      // default to the engine would drop the chart into the throwaway download
      // directory, where it is unreachable as soon as the call returns.
      const resolvedOutdir = args.outdir
        ? path.isAbsolute(String(args.outdir))
          ? args.outdir
          : path.resolve(sessionCwd || process.cwd(), String(args.outdir))
        : looksLikeUrl
          ? path.resolve(sessionCwd || process.cwd(), 'sheet_out')
          : undefined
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
          'sheet: no Python interpreter with av/librosa/numpy/scipy/soundfile was found, and a private ' +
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
      if (resolvedOutdir) cli.push('--outdir', String(resolvedOutdir))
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
      if (typeof args.maxSections === 'number' && Number.isFinite(args.maxSections)) {
        cli.push('--max-sections', String(Math.round(args.maxSections)))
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
