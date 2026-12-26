/**
 * Getting a reference clip from the user: a file, or the microphone.
 *
 * On the page rather than in the worker, because the browser's audio decoder and
 * the microphone exist only here.
 */

/** Same limit as the Python package; only the first 30 s are used. */
const MAX_REF_SEC = 60;
const REF_SAMPLE_RATE = 24_000;

/** The clip's length from its header, or 0 when it does not say (recordings). */
function headerDuration(clip: Blob): Promise<number> {
  return new Promise((resolve) => {
    const probe = new Audio();
    const url = URL.createObjectURL(clip);
    const done = (seconds: number) => {
      URL.revokeObjectURL(url);
      resolve(Number.isFinite(seconds) ? seconds : 0);
    };
    probe.onloadedmetadata = () => done(probe.duration);
    probe.onerror = () => done(0);
    probe.preload = 'metadata';
    probe.src = url;
  });
}

function checkLength(seconds: number): void {
  if (seconds > MAX_REF_SEC + 0.5) {
    throw new Error(`đoạn ghi âm dài ${seconds.toFixed(0)} giây, tối đa ${MAX_REF_SEC} giây.`);
  }
}

/** Any audio the browser can play, to mono at 24 kHz. */
export async function decodeReference(clip: Blob): Promise<Float32Array> {
  // Before decoding: an hour-long podcast would decode to hundreds of MB.
  checkLength(await headerDuration(clip));
  const context = new OfflineAudioContext(1, 1, REF_SAMPLE_RATE);
  let audio: AudioBuffer;
  try {
    audio = await context.decodeAudioData(await clip.arrayBuffer());
  } catch {
    throw new Error('trình duyệt không đọc được file âm thanh này.');
  }
  checkLength(audio.duration);
  const mono = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const channel = audio.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / audio.numberOfChannels;
  }
  return mono;
}

/** Records until `stop()`, or until the length limit. */
export async function startRecording(): Promise<{ stop: () => void; clip: Promise<Blob> }> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const recorder = new MediaRecorder(stream);
  const parts: Blob[] = [];
  recorder.ondataavailable = (event) => parts.push(event.data);
  const stop = () => { if (recorder.state !== 'inactive') recorder.stop(); };
  const timer = setTimeout(stop, MAX_REF_SEC * 1000);
  const clip = new Promise<Blob>((resolve) => {
    recorder.onstop = () => {
      clearTimeout(timer);
      stream.getTracks().forEach((track) => track.stop());
      resolve(new Blob(parts, { type: recorder.mimeType }));
    };
  });
  recorder.start();
  return { stop, clip };
}
