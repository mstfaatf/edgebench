/**
 * The site's glossary: one definition per term, used by the /glossary page and by <Term> popovers.
 *
 * Definitions describe how EdgeBench uses a term (see docs/*.md); they never contain measurement results.
 * Every page wraps the first meaningful use of a term in <Term id="...">, so an unknown id is a type error,
 * and every `related` id must be another entry (checked by the type below and by checkGlossary()).
 */

export const GLOSSARY_GROUPS = [
  { id: "precision", title: "Number formats and quantization" },
  { id: "hardware", title: "Hardware and software" },
  { id: "tools", title: "Tools" },
  { id: "measurements", title: "Measurements" },
  { id: "startup", title: "Session startup" },
  { id: "models", title: "Models, data and accuracy" },
  { id: "variants", title: "Graph variants and conditions" },
] as const;

export type GlossaryGroup = (typeof GLOSSARY_GROUPS)[number]["id"];

interface EntryShape {
  /** Anchor on /glossary and the id <Term> takes. */
  id: string;
  term: string;
  aliases?: readonly string[];
  group: GlossaryGroup;
  /**
   * One plain sentence (about 20 words at most), shown in the popover. For a tool (toolCard) it is also the
   * "What it is" text of the tool's card on /how-its-built, and may be two short sentences.
   */
  short: string;
  /** Two to four plain sentences. */
  long: string;
  /** A comparison from computer architecture, only where it genuinely helps. */
  analogy?: string;
  related?: readonly string[];
  /** A tool with a card on /how-its-built (anchor #tool-<id>), linked from the glossary entry and back. */
  toolCard?: true;
}

const ENTRIES = [
  // ------------------------------------------------------------ number formats and quantization
  {
    id: "fp32",
    term: "FP32",
    aliases: ["float32", "32-bit floating point"],
    group: "precision",
    short: "32-bit floating-point numbers: the format models are trained in and the most exact one measured here.",
    long:
      "FP32 is the standard IEEE 754 single-precision float. The models are trained and exported with FP32 weights " +
      "and activations, so the FP32 file on the CPU is the reference every other configuration is compared with. " +
      "The NPU has no FP32 arithmetic.",
    related: ["fp16", "int8", "npu-fp16"],
  },
  {
    id: "floating-point",
    term: "Floating point",
    aliases: ["float"],
    group: "precision",
    short: "A number format that stores a sign, an exponent (the scale) and a mantissa (the digits), like 1.5 × 2³.",
    long:
      "A floating-point number is the computer’s version of scientific notation: one sign bit, an exponent that sets " +
      "how large the number is, and a mantissa that holds its significant digits. More exponent bits give a wider " +
      "range; more mantissa bits give more exact digits. FP32 and FP16 are the two floating-point formats used here.",
    analogy: "Scientific notation in base 2: the exponent moves the binary point, the mantissa holds the digits.",
    related: ["exponent", "mantissa", "fp32", "fp16"],
  },
  {
    id: "exponent",
    term: "Exponent",
    group: "precision",
    short: "The part of a floating-point number that sets its scale: the power of two it is multiplied by.",
    long:
      "The exponent field decides the range of a floating-point format. FP32’s 8 exponent bits cover values from about " +
      "10⁻³⁸ to 10³⁸; FP16’s 5 bits cover only about 10⁻⁵ to 65,504, so very small or very large values can underflow " +
      "or overflow.",
    related: ["floating-point", "mantissa"],
  },
  {
    id: "mantissa",
    term: "Mantissa",
    aliases: ["significand", "fraction"],
    group: "precision",
    short: "The part of a floating-point number that holds its significant digits, and so its precision.",
    long:
      "The mantissa (also called the significand) decides how exactly a value is stored. FP32 keeps 23 mantissa bits, " +
      "about seven decimal digits; FP16 keeps 10, about three. Rounding to fewer mantissa bits is where FP16 results " +
      "start to differ from FP32 ones.",
    related: ["floating-point", "exponent"],
  },
  {
    id: "fp16",
    term: "FP16",
    aliases: ["half precision", "float16"],
    group: "precision",
    short: "16-bit floating-point numbers: half the size of FP32, with fewer significant digits and a smaller range.",
    long:
      "FP16 (IEEE 754 half precision) keeps about three significant decimal digits instead of about seven. " +
      "EdgeBench uses it only as a compute format on the NPU: the FP32 model file is loaded and the NPU computes it " +
      "in FP16. The file itself is never converted.",
    related: ["fp32", "npu-fp16"],
  },
  {
    id: "int8",
    term: "INT8",
    aliases: ["8-bit integer"],
    group: "precision",
    short: "8-bit integers: a model whose weights and activations are stored as small integers plus a scale factor.",
    long:
      "An INT8 model replaces most 32-bit floats with 8-bit integers, each standing for a real value through a scale " +
      "and a zero point. That makes the file about four times smaller and lets hardware use fast integer arithmetic. " +
      "The results can differ slightly from FP32, which is why accuracy is measured for every INT8 file.",
    analogy:
      "Like fixed-point arithmetic on a microcontroller: real numbers are represented by integers and a known scale.",
    related: ["quantization", "per-channel-quantization", "calibration", "fp32"],
  },
  {
    id: "quantization",
    term: "Quantization",
    group: "precision",
    short: "Converting a trained FP32 model to INT8 by choosing an integer scale for each weight and activation.",
    long:
      "Quantization maps the continuous FP32 values of a model onto 256 integer levels. EdgeBench uses static " +
      "quantization: the scales are fixed ahead of time from calibration data, so nothing is measured at run time. " +
      "Weights use signed 8-bit integers per output channel, activations unsigned 8-bit integers per tensor.",
    related: ["int8", "calibration", "per-channel-quantization", "qdq"],
  },
  {
    id: "per-channel-quantization",
    term: "Per-channel quantization",
    group: "precision",
    short: "Giving each output channel of a layer its own INT8 scale instead of one scale for the whole tensor.",
    long:
      "A convolution’s filters can have very different value ranges. With one scale per output channel, each " +
      "filter uses the full integer range, which keeps the INT8 model closer to FP32. EdgeBench quantizes weights " +
      "per channel and activations per tensor.",
    related: ["quantization", "int8"],
  },
  {
    id: "calibration",
    term: "Calibration",
    group: "precision",
    short: "Running sample inputs through the FP32 model to find the value ranges that INT8 scales must cover.",
    long:
      "Static quantization needs to know how large each activation gets. Calibration runs a fixed set of sample " +
      "inputs through the FP32 model and records the minimum and maximum of every activation; the INT8 scales are " +
      "chosen from them. Values outside the calibrated range are clipped to its ends when the INT8 model runs.",
    related: ["quantization", "int8"],
  },
  {
    id: "qdq",
    term: "QDQ",
    aliases: ["QuantizeLinear / DequantizeLinear"],
    group: "precision",
    short: "The ONNX format for INT8 models: quantize and dequantize nodes placed around ordinary operators.",
    long:
      "A QDQ model keeps the original operators and marks where values are INT8 with QuantizeLinear and " +
      "DequantizeLinear nodes. Execution providers that support INT8 recognize these patterns and run the " +
      "operators as integer code. Both the ONNX Runtime CPU provider and the NPU run the same QDQ file.",
    related: ["int8", "onnx", "quantization"],
  },
  {
    id: "npu-fp16",
    term: "NPU FP16",
    group: "precision",
    short: "The FP32 model file run on the NPU, which computes it in FP16. It is never an FP32 result.",
    long:
      "Because the NPU has no FP32 arithmetic, EdgeBench asks the QNN execution provider to compute FP32 models in " +
      "FP16 and records the compute precision as FP16. It answers how fast the NPU runs a model without " +
      "quantization, at a small cost in numeric accuracy.",
    related: ["fp16", "fp32", "npu", "qnn"],
  },

  // ------------------------------------------------------------ hardware and software
  {
    id: "cpu",
    term: "CPU",
    group: "hardware",
    short: "The laptop’s general-purpose processor cores, running the model through ONNX Runtime’s CPU provider.",
    long:
      "On the CPU, every model runs with a fixed, recorded number of threads. CPU latency depends more on what " +
      "else the machine is doing, on power settings and on temperature than NPU latency does, so EdgeBench records " +
      "the system state with every result.",
    related: ["npu", "cpu-threads", "execution-provider", "throttling"],
  },
  {
    id: "npu",
    term: "NPU",
    aliases: ["neural processing unit"],
    group: "hardware",
    short: "A neural processing unit: a separate processor built for the arithmetic of neural networks.",
    long:
      "The NPU of a Snapdragon X chip is Qualcomm’s Hexagon processor with its tensor accelerator (HTP). It runs " +
      "INT8 and FP16 arithmetic on many values at once, but not FP32. Programs reach it through a driver, so every " +
      "call has a fixed cost on the CPU side as well.",
    analogy: "Like a GPU, it is a coprocessor: the CPU prepares the work, hands it over and collects the result.",
    related: ["hexagon-htp", "snapdragon", "qnn", "accelerator-time", "per-call-overhead"],
  },
  {
    id: "hexagon-htp",
    term: "Hexagon (HTP)",
    aliases: ["HTP", "Hexagon Tensor Processor"],
    group: "hardware",
    short: "Qualcomm’s NPU design; HTP is the tensor accelerator inside it and the name of the QNN backend.",
    long:
      "Hexagon is Qualcomm’s DSP and NPU family; the Hexagon Tensor Processor (HTP) is the part that runs neural " +
      "network layers. In QNN, the HTP backend is the library that compiles a model for it and runs it.",
    related: ["npu", "qnn", "snapdragon"],
  },
  {
    id: "snapdragon",
    term: "Snapdragon",
    aliases: ["Snapdragon X"],
    group: "hardware",
    short: "Qualcomm’s family of ARM system-on-chips; the Snapdragon X series powers Windows laptops.",
    long:
      "A Snapdragon X chip combines ARM CPU cores, a GPU and an NPU on one die. All EdgeBench results come from one " +
      "Snapdragon X laptop running Windows natively on ARM64.",
    related: ["cpu", "npu", "hexagon-htp"],
  },
  {
    id: "execution-provider",
    term: "Execution provider",
    aliases: ["EP"],
    group: "hardware",
    short: "ONNX Runtime’s plug-in for one kind of hardware, such as the CPU or Qualcomm’s NPU.",
    long:
      "An execution provider decides which parts of a model it can run and compiles them for its device. EdgeBench " +
      "uses the CPU execution provider and the QNN execution provider. NPU runs are strict: if the QNN provider " +
      "cannot take every node of the model, the run fails instead of quietly running part of it on the CPU.",
    analogy: "Like a device driver: the same request, a different backend for each kind of hardware.",
    related: ["onnx-runtime", "qnn", "cpu", "npu"],
  },

  // ------------------------------------------------------------ measurements
  {
    id: "inference",
    term: "Inference",
    group: "measurements",
    short: "Running a trained model on an input to get its output, such as classifying one image.",
    long:
      "Training sets a model’s weights; inference only uses them. One inference call takes a batch of inputs and " +
      "returns one output per input. EdgeBench times inference calls and nothing else.",
    related: ["model", "latency", "batch-size"],
  },
  {
    id: "latency",
    term: "Latency",
    group: "measurements",
    short: "How long one inference call takes, in milliseconds: the model’s execution only.",
    long:
      "Each measured iteration times a single inference call. Preparing the input (decoding, resizing and " +
      "normalizing an image) is not included, because it depends on the application rather than on the device. " +
      "Lower is better.",
    related: ["p50", "percentile", "throughput", "iteration"],
  },
  {
    id: "p50",
    term: "p50 (median)",
    aliases: ["median"],
    group: "measurements",
    short: "The median latency: half of the measured calls were faster than this and half slower.",
    long:
      "p50 is the main number on this site. Unlike the mean, a few very slow calls hardly move it, so it describes " +
      "a typical call. Every reported percentile is an actual measured latency (nearest-rank method).",
    related: ["percentile", "latency", "latency-spike"],
  },
  {
    id: "percentile",
    term: "Percentile (p90, p99)",
    aliases: ["p90", "p99"],
    group: "measurements",
    short: "p90 and p99: the latency that 90% or 99% of calls stay under; they show the slow tail.",
    long:
      "Sort all measured latencies: p90 is the value 90% of the way up, p99 the value 99% of the way up. A big gap " +
      "between p50 and p99 means that occasional calls are much slower than usual.",
    related: ["p50", "latency-spike"],
  },
  {
    id: "throughput",
    term: "Throughput",
    group: "measurements",
    short: "How many inputs (samples) are processed per second; higher is better.",
    long:
      "Throughput is the batch size divided by the latency of one call, so a call that handles eight images at once " +
      "counts eight samples. Larger batches usually raise throughput even though each call takes longer.",
    related: ["batch-size", "latency"],
  },
  {
    id: "batch-size",
    term: "Batch size",
    aliases: ["batch"],
    group: "measurements",
    short: "How many inputs one inference call processes together; batch 1 means one image or window per call.",
    long:
      "Each model is exported with a fixed batch size (1, 4 or 8), one file per size. Batch 1 is the case of an " +
      "application handling one input at a time and is the main comparison; larger batches show how throughput " +
      "scales.",
    analogy: "Like sending several requests in one system call: the fixed cost per call is shared by more work.",
    related: ["throughput", "batch-equivalence", "per-call-overhead"],
  },
  {
    id: "iteration",
    term: "Iteration",
    group: "measurements",
    short: "One timed inference call inside a trial.",
    long:
      "A trial runs a fixed number of iterations back to back and times each one separately. All iterations are " +
      "kept, including unusually slow ones.",
    related: ["trial", "warm-up", "latency"],
  },
  {
    id: "warm-up",
    term: "Warm-up",
    group: "measurements",
    short: "Untimed calls at the start of a trial, so caches and clocks settle before measuring.",
    long:
      "The first calls on a fresh session are slower: memory is touched for the first time and the processor may " +
      "still be ramping up its clock. Warm-up calls run first and are left out of the statistics.",
    analogy: "Like discarding the first loop iterations of a micro-benchmark while the caches fill.",
    related: ["iteration", "trial"],
  },
  {
    id: "trial",
    term: "Trial",
    group: "measurements",
    short: "One measurement block: an idle pause, a fresh session, warm-up, then the timed iterations.",
    long:
      "Each run consists of several trials. Every trial starts with the same idle period and a newly created " +
      "session, so no trial benefits from the one before. If the trials of a run disagree too much, the result is " +
      "flagged.",
    related: ["iteration", "warm-up", "repetition", "session"],
  },
  {
    id: "repetition",
    term: "Repetition",
    group: "measurements",
    short: "An independent rerun of the same configuration; the site shows the median of three, with their range.",
    long:
      "Every published configuration was run three times, at different points of the benchmark suite. The value " +
      "shown is the median of the three results, and the range across them is shown alongside or on hover.",
    related: ["trial", "p50", "publishable"],
  },
  {
    id: "cpu-threads",
    term: "CPU threads",
    aliases: ["intra-op threads"],
    group: "measurements",
    short: "How many CPU threads ONNX Runtime uses to compute one call; always set explicitly and recorded.",
    long:
      "ONNX Runtime can split the work of one inference call across several cores. The default (one thread per " +
      "core) made CPU latency unstable on this machine, so every CPU run uses a fixed, recorded thread count.",
    related: ["cpu"],
  },
  {
    id: "speedup",
    term: "Speedup (×)",
    group: "measurements",
    short: "How many times faster one configuration is: the slower one’s p50 divided by the faster one’s.",
    long:
      "A speedup of 10× means the call takes a tenth of the time. Values below 1× mean the first-named " +
      "configuration is slower. Speedups divide medians, so they inherit the medians’ robustness to occasional slow " +
      "calls.",
    related: ["p50", "latency"],
  },
  {
    id: "accelerator-time",
    term: "Accelerator time",
    group: "measurements",
    short: "The part of an NPU call the NPU itself spends computing, as reported by its profiler.",
    long:
      "QNN can report how long the NPU worked on each inference. EdgeBench records it in a separate profiled " +
      "session, never in the timed ones. The difference between the latency and the accelerator time is the work " +
      "on the CPU side and the transfer to and from the NPU.",
    related: ["per-call-overhead", "latency", "npu"],
  },
  {
    id: "per-call-overhead",
    term: "Per-call overhead",
    aliases: ["host overhead"],
    group: "measurements",
    short: "The roughly fixed cost of each NPU call spent on the CPU and in transfers, not on the NPU.",
    long:
      "Every NPU call goes through ONNX Runtime, the QNN library and the driver before the NPU starts, and back " +
      "afterwards. That cost hardly depends on the model, so it dominates for very small models and matters little " +
      "for large ones.",
    analogy:
      "Like the fixed cost of a system call or a DMA setup: worth paying for a large transfer, not for a few bytes.",
    related: ["accelerator-time", "batch-size", "npu"],
  },
  {
    id: "latency-spike",
    term: "Latency spike",
    aliases: ["spike"],
    group: "measurements",
    short: "A single call more than twice as slow as its trial’s median and at least 0.25 ms slower.",
    long:
      "Likely causes are interrupts, context switches or page faults landing inside a timed call; the benchmark " +
      "does not record which. Spikes are reported " +
      "but never removed from the data. A result is flagged when spikes exceed 2% of its iterations or move its mean " +
      "by more than 5% (the mean shift); the median is barely affected.",
    related: ["p50", "percentile", "iteration"],
  },
  {
    id: "measurement-set",
    term: "Measurement set",
    aliases: ["latency set", "init set"],
    group: "measurements",
    short: "Which kind of run a result comes from: the latency set or the session-startup (init) set.",
    long:
      "The latency set uses long trials with a cached NPU session and measures steady-state latency. The init set " +
      "uses shorter trials and measures how long it takes to create a session. Both appear in the spike tables.",
    related: ["trial", "cold-init", "latency"],
  },
  {
    id: "log-scale",
    term: "Log scale",
    aliases: ["logarithmic axis"],
    group: "measurements",
    short: "A chart axis where each step multiplies the value, so very small and very large values both fit.",
    long:
      "On a logarithmic axis, the distance from 0.1 to 1 equals the distance from 1 to 10. It is used where the " +
      "values differ by orders of magnitude, such as CPU and NPU latencies; equal bar-length differences mean equal " +
      "ratios, not equal differences.",
    related: ["latency", "throughput"],
  },

  // ------------------------------------------------------------ session startup
  {
    id: "session",
    term: "Session",
    aliases: ["inference session"],
    group: "startup",
    short: "A model loaded and prepared by ONNX Runtime for one device, ready to run inference calls.",
    long:
      "Creating a session reads the model, optimizes it and, on the NPU, compiles it. An application creates a " +
      "session once and then calls it many times, so session startup and per-call latency are measured separately.",
    related: ["cold-init", "cached-init", "onnx-runtime"],
  },
  {
    id: "cold-init",
    term: "Cold init",
    aliases: ["cold start"],
    group: "startup",
    short: "Creating a session straight from the model file, compiling it for the device from scratch.",
    long:
      "On the CPU this is quick. On the NPU it includes setting up the NPU backend and compiling the whole graph, " +
      "which takes far longer. Every session costs this much if no compiled copy is cached.",
    analogy: "Like a cold cache: the first access pays the full cost of fetching from slow memory.",
    related: ["context-build", "cached-init", "break-even"],
  },
  {
    id: "context-build",
    term: "Context build",
    group: "startup",
    short: "Creating an NPU session that compiles the model and also saves the compiled graph to disk.",
    long:
      "The QNN execution provider can write the compiled graph as an EP context file. Building one costs about as " +
      "much as a cold init, because the compilation dominates; later sessions can load the context instead.",
    related: ["cold-init", "cached-init"],
  },
  {
    id: "cached-init",
    term: "Cached init",
    aliases: ["EP context", "context cache"],
    group: "startup",
    short: "Creating an NPU session from a previously saved compiled graph (an EP context), skipping compilation.",
    long:
      "A cached EP context is only valid for the exact model, software versions, options and device it was built " +
      "with, so EdgeBench keys its cache by all of them and checks that the cached and freshly compiled sessions " +
      "give identical outputs. Loading a context is much faster than compiling.",
    analogy: "Like a warm cache: the expensive work was done earlier and its result is reused.",
    related: ["cold-init", "context-build", "break-even"],
  },
  {
    id: "break-even",
    term: "Break-even",
    group: "startup",
    short: "After how many calls the NPU’s slower startup is paid back by its faster calls.",
    long:
      "An NPU session takes longer to create than a CPU session but each call is faster. Counting startup plus " +
      "calls, the NPU is ahead once the time saved per call has added up to the extra startup time. If the NPU is " +
      "not faster per call, it never breaks even.",
    analogy: "Like amortizing a one-time setup cost over the number of operations that use it.",
    related: ["cold-init", "cached-init", "speedup"],
  },

  // ------------------------------------------------------------ models, data and accuracy
  {
    id: "model",
    term: "Model",
    aliases: ["neural network"],
    group: "models",
    short: "A trained neural network: a fixed sequence of arithmetic layers and the weights they use.",
    long:
      "A model turns an input tensor (an image, a window of sensor readings) into an output tensor (class scores, a " +
      "reconstruction) using weights learned in training. EdgeBench measures four models, each in several files " +
      "that differ in number format, batch size or graph variant.",
    related: ["inference", "onnx", "tensor"],
  },
  {
    id: "tensor",
    term: "Tensor",
    group: "models",
    short: "A multi-dimensional array of numbers: the input, output and weights of a model.",
    long:
      "A tensor has a data type (such as float32) and a shape. An image input of shape [1, 3, 224, 224] is one " +
      "image (the batch dimension), three colour channels, 224 by 224 pixels.",
    related: ["model", "batch-size"],
  },
  {
    id: "image-classification",
    term: "Image classification",
    group: "models",
    short: "Naming what a photo shows by picking one of a fixed list of categories.",
    long:
      "The three image models output a score for each of the 1,000 ImageNet categories; the highest score is the " +
      "prediction. Accuracy counts how often that prediction is the labelled category.",
    related: ["top-1", "imagenetv2", "mobilenetv2", "resnet-18", "efficientnet-lite0"],
  },
  {
    id: "mobilenetv2",
    term: "MobileNetV2",
    group: "models",
    short: "A small, fast image classifier designed for phones, using lightweight depthwise convolutions.",
    long:
      "MobileNetV2 (2018) was designed to run on mobile processors, with far fewer operations than older networks " +
      "of similar accuracy. EdgeBench uses torchvision’s ImageNet weights.",
    related: ["image-classification", "resnet-18", "efficientnet-lite0"],
  },
  {
    id: "resnet-18",
    term: "ResNet-18",
    group: "models",
    short: "A classic 18-layer image classifier with shortcut connections; the largest model measured here.",
    long:
      "ResNet-18 is the smallest of the residual networks (2015), whose shortcut connections made deep networks " +
      "trainable. It uses ordinary convolutions and has the most arithmetic per image of the models here. " +
      "EdgeBench uses torchvision’s ImageNet weights.",
    related: ["image-classification", "mobilenetv2", "efficientnet-lite0"],
  },
  {
    id: "efficientnet-lite0",
    term: "EfficientNet-Lite0",
    group: "models",
    short: "The smallest EfficientNet-Lite image classifier, a variant adapted for mobile and edge accelerators.",
    long:
      "EfficientNet-Lite removes the parts of EfficientNet that edge accelerators handle poorly, which also makes " +
      "it quantize well. EdgeBench uses weights trained by the timm library.",
    related: ["image-classification", "mobilenetv2", "resnet-18"],
  },
  {
    id: "conv1d-autoencoder",
    term: "Conv1D autoencoder",
    aliases: ["autoencoder"],
    group: "models",
    short: "A tiny model that compresses a window of sensor readings and rebuilds it, to spot unusual windows.",
    long:
      "The autoencoder squeezes 128 consecutive temperature readings through a narrow middle layer and " +
      "reconstructs them. Windows it cannot rebuild well are flagged as anomalous. It has only a few thousand " +
      "weights, so fixed per-call costs dominate its latency.",
    related: ["anomaly-detection", "reconstruction-error", "nab", "per-call-overhead"],
  },
  {
    id: "imagenetv2",
    term: "ImageNetV2",
    group: "models",
    short: "A newer test set for ImageNet classifiers, deliberately harder than the original validation images.",
    long:
      "ImageNetV2 was collected years after ImageNet, following the same process, to test whether models " +
      "generalize to new images. Models score lower on it by design, so the top-1 accuracies here are lower than the " +
      "figures usually quoted for these models on the original ImageNet validation set. Compare configurations with " +
      "each other, not with published ImageNet numbers.",
    related: ["top-1", "image-classification"],
  },
  {
    id: "top-1",
    term: "Top-1 accuracy",
    aliases: ["top-1"],
    group: "models",
    short: "The share of images whose highest-scoring category is the correct one.",
    long:
      "Top-1 accuracy is the main accuracy measure for the image models. Differences between configurations are " +
      "given in percentage points and tested for statistical significance.",
    related: ["top-5", "imagenetv2", "confidence-interval", "percentage-point"],
  },
  {
    id: "top-5",
    term: "Top-5 accuracy",
    aliases: ["top-5"],
    group: "models",
    short: "The share of images whose correct category is among the model’s five highest scores.",
    long:
      "Top-5 is more forgiving than top-1: it counts a prediction as right when the correct category is anywhere " +
      "in the model’s first five guesses.",
    related: ["top-1"],
  },
  {
    id: "percentage-point",
    term: "Percentage point",
    aliases: ["points"],
    group: "models",
    short: "The plain difference between two percentages: 60% to 59% is a drop of one point.",
    long:
      "Accuracy differences are given in percentage points, not as a percentage of the accuracy, so −0.4 points " +
      "means 0.4% of the images, whatever the accuracy itself is.",
    related: ["top-1"],
  },
  {
    id: "confidence-interval",
    term: "Confidence interval",
    aliases: ["95% CI"],
    group: "models",
    short: "The range in which the true accuracy plausibly lies, given that only a sample of images was tested.",
    long:
      "Ten thousand test images are a sample, so a measured accuracy has some uncertainty. The 95% interval " +
      "(Wilson method) is the range that would contain the true value in 95% of such samples. It is wider than the " +
      "differences between configurations, which is why configurations are compared image by image instead.",
    related: ["mcnemar-test", "top-1"],
  },
  {
    id: "mcnemar-test",
    term: "McNemar test",
    group: "models",
    short: "A test of whether two configurations really differ, using only the images exactly one of them gets right.",
    long:
      "When two configurations are run on the same images, most images are right (or wrong) for both. McNemar’s " +
      "exact test looks only at the images where they disagree and asks whether one side wins more often than a " +
      "coin toss would explain. Its p-value says how surprising the difference would be if there were none.",
    related: ["statistical-significance", "confidence-interval"],
  },
  {
    id: "statistical-significance",
    term: "Statistical significance",
    aliases: ["p-value", "significant"],
    group: "models",
    short: "A difference is called significant when its p-value is below 0.05: unlikely to be chance alone.",
    long:
      "The p-value is the probability of seeing a difference at least this large if the two configurations were " +
      "really equally accurate. Below 0.05, the difference is called significant. A non-significant difference is " +
      "not proof of equality, only that the data cannot tell the two apart.",
    related: ["mcnemar-test"],
  },
  {
    id: "anomaly-detection",
    term: "Anomaly detection",
    group: "models",
    short: "Flagging data that looks unlike the normal data a model was trained on.",
    long:
      "The autoencoder learns what normal sensor readings look like. A window whose reconstruction error is above a " +
      "threshold, chosen on anomaly-free validation data, is flagged as anomalous. Its results are scored against " +
      "labelled anomaly periods.",
    related: ["conv1d-autoencoder", "reconstruction-error", "roc-auc", "f1"],
  },
  {
    id: "reconstruction-error",
    term: "Reconstruction error",
    group: "models",
    short: "How far the autoencoder’s rebuilt window is from the original: the mean squared difference.",
    long:
      "A well-trained autoencoder rebuilds normal windows closely and unusual ones poorly, so the error works as an " +
      "anomaly score: the higher it is, the more unusual the window.",
    related: ["anomaly-detection", "conv1d-autoencoder"],
  },
  {
    id: "nab",
    term: "NAB",
    aliases: ["Numenta Anomaly Benchmark"],
    group: "models",
    short: "The Numenta Anomaly Benchmark: public time series with labelled anomaly periods.",
    long:
      "The autoencoder uses NAB’s machine-temperature series, temperature readings of an industrial machine every " +
      "five minutes with four labelled anomalies, including the failure at the end. It is split into training, " +
      "validation and test parts.",
    related: ["anomaly-detection", "conv1d-autoencoder"],
  },
  {
    id: "roc-auc",
    term: "ROC-AUC",
    group: "models",
    short: "How well the anomaly score ranks anomalous windows above normal ones, over all thresholds: 1 is perfect.",
    long:
      "ROC-AUC is the probability that a randomly chosen anomalous window gets a higher score than a randomly " +
      "chosen normal one. 0.5 is no better than chance. It does not depend on where the threshold is set.",
    related: ["pr-auc", "anomaly-detection"],
  },
  {
    id: "pr-auc",
    term: "PR-AUC",
    group: "models",
    short: "The average precision over all thresholds; stricter than ROC-AUC when anomalies are rare.",
    long:
      "PR-AUC summarizes how precision changes as the threshold is lowered to catch more anomalies. Because it " +
      "looks at the flagged windows rather than all windows, it reveals false alarms that ROC-AUC can hide when " +
      "normal windows far outnumber anomalous ones.",
    related: ["roc-auc", "precision-metric", "recall"],
  },
  {
    id: "precision-metric",
    term: "Precision (detection)",
    aliases: ["precision"],
    group: "models",
    short: "Of the windows flagged as anomalous, the share that really are. Not the number-format meaning.",
    long:
      "High precision means few false alarms. In anomaly detection, precision is a property of the threshold: a " +
      "higher threshold usually raises precision and lowers recall.",
    related: ["recall", "f1"],
  },
  {
    id: "recall",
    term: "Recall",
    group: "models",
    short: "Of the truly anomalous windows, the share that were flagged.",
    long:
      "High recall means few missed anomalies. It trades off against precision: flagging more windows catches more " +
      "anomalies but also raises more false alarms.",
    related: ["precision-metric", "f1"],
  },
  {
    id: "f1",
    term: "F1 score",
    aliases: ["F1"],
    group: "models",
    short: "One number combining precision and recall (their harmonic mean); high only if both are high.",
    long:
      "F1 is 2 × precision × recall / (precision + recall). It rewards a threshold that keeps both false alarms and " +
      "missed anomalies low.",
    related: ["precision-metric", "recall"],
  },

  // ------------------------------------------------------------ graph variants and conditions
  {
    id: "computation-graph",
    term: "Computation graph",
    aliases: ["graph"],
    group: "variants",
    short: "A model written as a network of operations (nodes) that pass tensors to each other, plus the weights.",
    long:
      "An ONNX file stores a model as a graph: each node is one operation, such as a convolution or an addition, " +
      "and the edges carry the tensors between them. Runtimes and NPU compilers rearrange and fuse these nodes " +
      "before running them, so two graphs that compute the same function can run at different speeds.",
    analogy: "Like a compiler’s intermediate representation: the same program, expressed as operations a backend can reorder and fuse.",
    related: ["graph-variant", "onnx", "finalization-mode"],
  },
  {
    id: "graph-variant",
    term: "Graph variant",
    aliases: ["model variant"],
    group: "variants",
    short: "One of several computation graphs of the same model that give the same answers but are built differently.",
    long:
      "The same trained model can be exported in slightly different forms, for example with the input " +
      "normalization inside or outside the model, or compiled for the NPU with different settings. The answers " +
      "stay the same (or, after quantization, equally accurate), but the speed can differ.",
    related: ["computation-graph", "folded-normalization", "finalization-mode"],
  },
  {
    id: "convolution",
    term: "Convolution",
    aliases: ["conv", "convolutional layer"],
    group: "variants",
    short: "A layer that slides small weight filters over an image and sums the products at every position.",
    long:
      "Convolutions are the main building block of the image models. The first convolution reads the input pixels " +
      "directly, which is why the input normalization can be merged into its weights.",
    related: ["padding", "folded-normalization"],
  },
  {
    id: "padding",
    term: "Padding",
    group: "variants",
    short: "Extra values added around the edges of an image so a convolution’s filters can also cover the border.",
    long:
      "A convolution normally pads its input with zeros. When normalization is folded into the first convolution, " +
      "the padding has to hold the per-channel mean instead, so that the border pixels come out exactly as in the " +
      "original model.",
    related: ["convolution", "folded-normalization"],
  },
  {
    id: "profiling",
    term: "Profiling",
    aliases: ["QNN profiling"],
    group: "measurements",
    short: "A separate, instrumented run in which the NPU backend reports how long its operations took.",
    long:
      "The QNN backend can report the accelerator time of each inference and, in detailed mode, cycle counts per " +
      "operation. Profiling slows the run down, so EdgeBench only does it in a separate pass and never uses that " +
      "pass for the published latency.",
    related: ["accelerator-time", "qnn"],
  },
  {
    id: "normalization",
    term: "Normalization",
    group: "variants",
    short: "Shifting and scaling input pixels (subtract a mean, divide by a standard deviation) before the model.",
    long:
      "Image models are trained on normalized pixels, so every input must be normalized the same way. It can happen " +
      "outside the model, as a separate step before each call, or be built into the model’s first layer.",
    related: ["folded-normalization", "external-normalization"],
  },
  {
    id: "folded-normalization",
    term: "Folded normalization",
    group: "variants",
    short: "Normalization built into the model’s first convolution, so the model takes raw [0, 1] pixels.",
    long:
      "Because normalization is a linear operation, it can be merged into the weights of the first convolution " +
      "(with padding filled with the mean so the borders stay exact). The model then does the whole computation " +
      "from pixels to scores. The published latencies of the image models use the folded files.",
    related: ["normalization", "external-normalization"],
  },
  {
    id: "external-normalization",
    term: "External normalization",
    group: "variants",
    short: "Normalization done by the caller before the model; the model expects already-normalized input.",
    long:
      "This is how the models are exported originally. The normalization step is not part of the timed call. The " +
      "INT8 files with external normalization are measured as a secondary configuration to compare with the " +
      "folded ones.",
    related: ["normalization", "folded-normalization"],
  },
  {
    id: "finalization-mode",
    term: "Graph finalization mode",
    aliases: ["finalization mode"],
    group: "variants",
    short: "A QNN option for how hard the NPU compiler optimizes the graph; mode 1 optimizes less.",
    long:
      "When the NPU backend finalizes a compiled graph it can spend more or less effort optimizing it. EdgeBench " +
      "uses the default. Mode 1 is measured as an alternative because it makes the INT8 image models compute the " +
      "same outputs at batch 8 as at batch 1, at a latency cost.",
    related: ["batch-equivalence", "qnn"],
  },
  {
    id: "batch-equivalence",
    term: "Batch equivalence",
    group: "variants",
    short: "Whether a model at batch 4 or 8 computes exactly what it computes at batch 1, input by input.",
    long:
      "A larger batch should only change speed, not results. On the NPU with default settings, the INT8 image " +
      "models at batch 8 compute slightly different outputs from batch 1: the NPU compiles their final layer " +
      "differently above a certain batch size. Their accuracy is the same, but such a result is marked because it measures a " +
      "different computation.",
    related: ["batch-size", "finalization-mode"],
  },
  {
    id: "burst-latency",
    term: "Burst latency",
    group: "variants",
    short: "Latency measured in short runs on a rested, cool machine; what the published numbers are.",
    long:
      "Every trial starts after an idle pause on a machine confirmed to be at its thermal baseline. That describes " +
      "a model on a machine that is not already busy. Latency during long continuous work is a separate question " +
      "(sustained load).",
    related: ["sustained-load", "thermal-recovery"],
  },
  {
    id: "sustained-load",
    term: "Sustained load",
    group: "variants",
    short: "Running a model continuously for minutes to see whether latency drifts as the machine heats up.",
    long:
      "Before each benchmark suite, a model runs for several minutes on the CPU and on the NPU, and the median " +
      "latency of each half-minute window is recorded. The drift is reported as information about the device; it " +
      "never decides whether results are published.",
    related: ["throttling", "burst-latency", "thermal-recovery"],
  },
  {
    id: "throttling",
    term: "Throttling",
    aliases: ["thermal throttling"],
    group: "variants",
    short: "A processor lowering its clock speed when it gets hot, which makes the same work take longer.",
    long:
      "A laptop has limited cooling, so under long, heavy load the processor slows itself down to stay within its " +
      "temperature and power limits. It is one possible reason CPU latency can rise during continuous work. EdgeBench " +
      "did not record temperatures or clock speeds, so it does not know whether it happened in its runs.",
    analogy: "The CPU lowering its clock speed when hot: the same instructions, fewer of them per second.",
    related: ["sustained-load", "thermal-recovery"],
  },
  {
    id: "clock-speed",
    term: "Clock speed",
    aliases: ["clock frequency"],
    group: "hardware",
    short: "How many cycles per second a processor runs; fewer cycles per second means the same work takes longer.",
    long:
      "A processor does its work in clock cycles. Its clock speed is not fixed: the system raises or lowers it with " +
      "load, temperature and power limits. EdgeBench does not record clock speeds.",
    related: ["frequency-scaling", "throttling"],
  },
  {
    id: "frequency-scaling",
    term: "Dynamic frequency scaling",
    aliases: ["DVFS"],
    group: "hardware",
    short: "The system changing a processor’s clock speed while it runs, to save power or limit heat.",
    long:
      "Instead of running at one speed, a modern processor adjusts its clock (and with it its voltage) many times a " +
      "second. Throttling is the case where it is held back because of temperature or power limits.",
    related: ["clock-speed", "throttling"],
  },
  {
    id: "thermal-probe",
    term: "Thermal probe",
    group: "variants",
    short: "A short, fixed benchmark repeated to see whether the machine is as fast as it was when rested.",
    long:
      "The probe always runs the same model on the CPU. Its first result, taken before anything heats the machine, " +
      "is the baseline; later probes are compared with it. It measures speed, not temperature.",
    related: ["thermal-recovery", "throttling", "publishable"],
  },
  {
    id: "thermal-recovery",
    term: "Thermal recovery",
    aliases: ["thermal baseline"],
    group: "variants",
    short: "Waiting until a short probe benchmark is back at its cool-machine speed before measuring.",
    long:
      "At the start of a suite, a fixed 10-second probe sets a baseline on the cool machine. Before the runs, and " +
      "again between them, the probe repeats; a run only counts if the machine was no more than a small tolerance " +
      "slower than the baseline. A faster probe always counts, because heat only makes a machine slower.",
    related: ["throttling", "publishable", "burst-latency"],
  },
  {
    id: "publishable",
    term: "Publishable",
    group: "variants",
    short: "A run that met every condition for publication: checks passed, machine idle and recovered, clean build.",
    long:
      "Before a benchmark suite, a pre-flight gate checks power settings, sleep timers, background load, the NPU " +
      "setup and the machine’s thermal state. A run is publishable only if the gate passed and the machine was " +
      "verified cool when it started. Only publishable runs appear on this site.",
    related: ["thermal-recovery", "repetition"],
  },
  {
    id: "pre-flight-gate",
    term: "Pre-flight gate",
    group: "variants",
    short: "The checks a benchmark suite must pass before its first run: power, sleep, idle machine, health and thermal state.",
    long:
      "The gate checks that the laptop is on AC power in its best-performance mode, will not go to sleep during the " +
      "suite, has no other program using the NPU and is idle, that the benchmark’s own health check passes, and " +
      "that a short thermal probe gives a baseline. If a check fails, the suite stops before measuring anything. " +
      "Every check and what it measured is recorded in the suite’s manifest.",
    related: ["publishable", "thermal-probe", "thermal-recovery"],
  },
  {
    id: "balanced-latin-square",
    term: "Balanced Latin square",
    group: "measurements",
    short: "A run order in which every configuration goes first equally often and follows every other equally often.",
    long:
      "If configurations always ran in the same order, the same one would always pay for a cold start and the same " +
      "one would always follow the same neighbour. In a balanced Latin square each round uses a different order, so " +
      "over a full cycle of rounds no configuration is favoured by its position. The order depends only on the " +
      "configuration list, not on a random seed, so it can be repeated exactly.",
    related: ["repetition", "trial"],
  },
  {
    id: "provenance",
    term: "Provenance",
    group: "measurements",
    short: "The record of where each published result came from: which run, which attempt, and a fingerprint of every file.",
    long:
      "For every published configuration, the provenance file lists the three attempts that were published, the " +
      "suite and run each came from, where the original files were, and the SHA-256 of each file. A reader can " +
      "check any published file against that record.",
    related: ["sha-256", "publishable"],
  },
  {
    id: "sha-256",
    term: "SHA-256",
    aliases: ["SHA256", "checksum"],
    group: "measurements",
    short: "A fingerprint of a file’s contents: if even one byte changes, the fingerprint changes.",
    long:
      "EdgeBench records the SHA-256 of every model file, result file and latency file it uses, so a file can be " +
      "checked against the record and a changed file is noticed. It is also used to name things that must not " +
      "depend on a name, such as a run’s identity.",
    related: ["provenance"],
  },
  {
    id: "git-tag",
    term: "Git tag",
    aliases: ["tag", "release tag"],
    group: "measurements",
    short: "A permanent name for one exact state of the repository, so the files can be found again unchanged.",
    long:
      "The published dataset has a tag. Opening the repository at that tag shows the files exactly as they were " +
      "when the dataset was frozen, even if the project has moved on since.",
    related: ["provenance"],
  },
  {
    id: "spot-check",
    term: "Spot check",
    group: "measurements",
    short: "A short rerun of a few published configurations on your own device, compared with the published numbers.",
    long:
      "Rather than repeating the whole measurement, a spot check repeats a handful of configurations under the same " +
      "conditions and reports, for each, whether the new value falls inside the published range or close to its " +
      "median. It tests whether a machine reproduces the published numbers.",
    related: ["publishable", "provenance"],
  },
  {
    id: "mit-license",
    term: "MIT License",
    group: "measurements",
    short: "A permissive open-source license: the code may be used, copied, changed and shared, with the notice kept.",
    long:
      "EdgeBench’s own code is released under it. It does not cover the published data, which has its own license, " +
      "or the third-party components EdgeBench downloads, which each have their own terms.",
    related: ["cc-by"],
  },
  {
    id: "cc-by",
    term: "CC BY 4.0",
    aliases: ["Creative Commons Attribution 4.0"],
    group: "measurements",
    short:
      "A Creative Commons license: the data may be used, shared and changed for any purpose, as long as you credit the source.",
    long:
      "EdgeBench’s published benchmark data is released under it, so you may reuse the numbers, including in your own " +
      "work, if you name the source, link the license and say if you changed anything. It covers the data only, not the code.",
    related: ["mit-license"],
  },
  {
    id: "bit-identical",
    term: "Bit-identical",
    group: "models",
    short: "Two outputs that match in every byte, not merely close to each other.",
    long:
      "The C++ benchmark and the Python reference run the same model file with the same ONNX Runtime version and " +
      "settings, and their outputs are compared byte for byte, with no tolerance. This shows the benchmark computes " +
      "exactly what the reference computes, so accuracy measured in Python holds for it too.",
    related: ["onnx-runtime", "batch-equivalence"],
  },
  {
    id: "strict-mode",
    term: "Strict mode",
    group: "hardware",
    short: "An NPU setting that makes session creation fail instead of silently running part of the model on the CPU.",
    long:
      "Without it, a model that has an operation the NPU cannot run would still work, with that part quietly on the " +
      "CPU, and the timing would mix the two devices. In strict mode such a model is refused, so every NPU number " +
      "is a measurement of the NPU alone.",
    related: ["npu", "execution-provider", "qnn"],
  },
  {
    id: "iobinding",
    term: "IoBinding",
    group: "measurements",
    short: "An ONNX Runtime feature that sets up input and output buffers once, so the timed call does not allocate them.",
    long:
      "The benchmark’s default timed call uses buffers bound before the first iteration. The measured time then " +
      "covers running the model, not creating tensors for every call. Plain calls are available and give the same " +
      "outputs.",
    related: ["onnx-runtime", "per-call-overhead"],
  },
  {
    id: "json-schema",
    term: "JSON schema",
    aliases: ["results schema", "schema"],
    group: "hardware",
    short: "A machine-readable description of what a JSON file must contain, used to reject files with a missing or wrong field.",
    long:
      "Every result file, suite manifest and site data file is checked against a schema with a version number. " +
      "Once a version is frozen it is never changed; a change in shape means a new version, and older files still " +
      "validate against the version they were written for.",
    related: ["provenance", "continuous-integration"],
  },
  {
    id: "static-export",
    term: "Static export",
    group: "hardware",
    short: "A website built ahead of time into plain HTML, CSS and JavaScript files, with no server computing pages.",
    long:
      "The website is generated once from the data files and can be served by any static file host. Because the " +
      "data is fixed at build time, a page can only show what the data files contain.",
    related: ["json-schema"],
  },
  // ------------------------------------------------------------ tools (each has a card on /how-its-built)
  {
    id: "python",
    term: "Python",
    group: "tools",
    toolCard: true,
    short:
      "A general-purpose programming language that is quick to write and read, and the usual language of " +
      "machine-learning libraries.",
    long:
      "Everything around the timed runs is Python: downloading and checking the data, exporting and quantizing the " +
      "models, measuring accuracy, validating and publishing the results, and building this website’s data. Scripts " +
      "that run models refuse to start under anything but a native Windows on Arm Python, so nothing is measured " +
      "under emulation.",
    related: ["pytorch", "numpy", "pandas", "pytest"],
  },
  {
    id: "cpp",
    term: "C++",
    group: "tools",
    toolCard: true,
    short:
      "A compiled programming language: the program is translated ahead of time into the processor’s own " +
      "instructions, so it adds very little overhead of its own.",
    long:
      "The benchmark engine, edgebench, is a C++ program. It loads ONNX Runtime, runs each model on the CPU or the " +
      "NPU, times every call and writes the result files.",
    related: ["cmake", "googletest", "onnx-runtime"],
  },
  {
    id: "pytorch",
    term: "PyTorch",
    aliases: ["torch", "torchvision", "timm"],
    group: "tools",
    toolCard: true,
    short:
      "A widely used open-source Python library for building and training machine-learning models. torchvision " +
      "and timm are collections of ready-made models built on it.",
    long:
      "The three image models are published as PyTorch models (MobileNetV2 and ResNet-18 in torchvision, " +
      "EfficientNet-Lite0 in timm). EdgeBench loads their pretrained weights, checks each weight file by SHA-256 and " +
      "exports every model to ONNX with PyTorch’s own exporter.",
    related: ["onnx", "model", "python"],
  },
  {
    id: "tensorflow-keras",
    term: "TensorFlow and Keras",
    aliases: ["TensorFlow", "Keras", "tf2onnx", "Google Colab"],
    group: "tools",
    toolCard: true,
    short:
      "Google’s machine-learning library (TensorFlow) and its interface for describing a model layer by layer " +
      "(Keras).",
    long:
      "The autoencoder is built with Keras and trained in a notebook in Google Colab, then converted to ONNX there " +
      "with a converter called tf2onnx. TensorFlow has no native build for Windows on Arm, so it is never installed " +
      "on the benchmark machine; only the exported files come back to the repository.",
    related: ["conv1d-autoencoder", "onnx"],
  },
  {
    id: "numpy",
    term: "NumPy",
    group: "tools",
    toolCard: true,
    short: "A Python library for fast math on whole grids of numbers at once, instead of one number at a time.",
    long:
      "Images, time-series windows, calibration data, model outputs and the saved reference outputs are all NumPy " +
      "arrays. ONNX Runtime’s Python interface takes and returns NumPy arrays, so the scripts that prepare, quantize " +
      "and evaluate the models all share the same data.",
    related: ["bit-identical", "calibration", "python"],
  },
  {
    id: "pandas",
    term: "pandas",
    group: "tools",
    toolCard: true,
    short:
      "A Python library for tables of data: rows and named columns that code can filter, group and summarize, much " +
      "like a spreadsheet.",
    long:
      "One script reads the published results into a table with one row per measured attempt, groups it by model " +
      "and configuration, takes medians and ranges, and writes the website’s data files. The website does not " +
      "calculate anything itself.",
    related: ["json-schema", "repetition", "python"],
  },
  {
    id: "onnx",
    term: "ONNX",
    aliases: ["Open Neural Network Exchange"],
    group: "tools",
    toolCard: true,
    short:
      "An open file format for trained models: a graph of standard operations plus their weights. It lets models " +
      "from different frameworks run on the same engine.",
    long:
      "The models here come from PyTorch and from Keras; both are exported to ONNX, so the CPU and the NPU run " +
      "exactly the same files. The folded variants and the autoencoder’s simplified graph are made by editing ONNX " +
      "graphs directly with the onnx Python package.",
    related: ["onnx-runtime", "model", "qdq"],
  },
  {
    id: "onnx-runtime",
    term: "ONNX Runtime",
    aliases: ["ORT"],
    group: "tools",
    toolCard: true,
    short:
      "Microsoft’s open-source engine that loads ONNX models and runs them, handing the work to a plug-in for each " +
      "kind of hardware.",
    long:
      "Every model is run through ONNX Runtime, one pinned version for all results, by the C++ engine and by the " +
      "Python scripts alike. Its CPU execution provider covers the CPU, Qualcomm’s QNN execution provider covers the " +
      "NPU, and its quantization tools produce the INT8 models.",
    related: ["onnx", "execution-provider", "session", "quantization"],
  },
  {
    id: "qnn",
    term: "QNN",
    aliases: ["Qualcomm AI Engine Direct", "QNN execution provider", "QAIRT SDK"],
    group: "tools",
    toolCard: true,
    short:
      "Qualcomm’s libraries for running machine-learning models on its chips. Their ONNX Runtime execution provider is how " +
      "a model reaches the NPU.",
    long:
      "The QNN execution provider is a plug-in for ONNX Runtime that hands a model to QNN’s HTP backend, which " +
      "compiles it for the Hexagon NPU and runs it. The QNN libraries ship as part of Qualcomm’s QAIRT SDK. " +
      "EdgeBench registers the plug-in at run time and requires it to take every node of the model.",
    related: ["execution-provider", "hexagon-htp", "npu", "strict-mode"],
  },
  {
    id: "cmake",
    term: "CMake",
    group: "tools",
    toolCard: true,
    short:
      "A build tool: a recipe that describes a C++ program’s source files and dependencies once and tells the " +
      "compiler how to build it.",
    long:
      "CMake builds the benchmark engine and its tests with Microsoft’s C++ compiler (MSVC, part of Visual Studio): " +
      "for Windows on Arm, and as a CPU-only build for ordinary 64-bit Windows so the tests also run on standard " +
      "hosted machines.",
    related: ["cpp", "googletest", "continuous-integration"],
  },
  {
    id: "googletest",
    term: "GoogleTest",
    aliases: ["gtest"],
    group: "tools",
    toolCard: true,
    short: "A testing library for C++: small test functions that check the program’s behaviour and report any that fail.",
    long:
      "The engine’s tests are GoogleTest programs, run through CMake’s test runner (CTest) and labelled by what they " +
      "need: nothing, ONNX Runtime, the model files, or the NPU. Among them is the check that the engine’s outputs " +
      "match the Python reference outputs bit for bit.",
    related: ["cpp", "cmake", "bit-identical"],
  },
  {
    id: "pytest",
    term: "pytest",
    group: "tools",
    toolCard: true,
    short: "A testing tool for Python: it finds test functions, runs them and reports the ones that fail.",
    long:
      "The tests of the Python tooling run with pytest, on the benchmark machine and in continuous integration. They " +
      "cover the validators, the statistics, the model registry and recipes, the publishing step and the website’s " +
      "data builder.",
    related: ["python", "continuous-integration"],
  },
  {
    id: "github-actions",
    term: "GitHub Actions",
    group: "tools",
    toolCard: true,
    short: "GitHub’s built-in automation service: it runs scripts on GitHub’s own machines whenever a change is pushed.",
    long:
      "Two workflows run on every push: one builds and tests the engine on 64-bit Windows and on Windows on Arm and " +
      "checks the published data and the documentation; the other checks and builds this website. No measurement " +
      "runs there.",
    related: ["continuous-integration", "pytest", "googletest"],
  },
  {
    id: "nextjs",
    term: "Next.js",
    group: "tools",
    toolCard: true,
    short:
      "A framework for building websites with React (a JavaScript library for page components) that can export a " +
      "whole site as plain files.",
    long:
      "This website is a Next.js project built as a static export: every page, including one page per model, is " +
      "generated once from the data files, and the result is plain HTML, CSS and JavaScript with no server or " +
      "database behind it.",
    related: ["static-export", "typescript", "hydration"],
  },
  {
    id: "typescript",
    term: "TypeScript",
    group: "tools",
    toolCard: true,
    short:
      "JavaScript with types: the shape of every value is declared, and a checker finds mismatches before the code " +
      "runs.",
    long:
      "The website is written in TypeScript. The data files’ shapes, the glossary’s term ids and the repository " +
      "files the site links to are all types, so a renamed field, an unknown term or a missing file key fails the " +
      "type check instead of producing a broken page.",
    related: ["nextjs", "json-schema"],
  },
  {
    id: "tailwind-css",
    term: "Tailwind CSS",
    aliases: ["Tailwind"],
    group: "tools",
    toolCard: true,
    short: "A styling toolkit: the look of each element is set with short class names written right in the page markup.",
    long:
      "Tailwind CSS styles every page of this website. The page, text and accent colours of the light and dark themes " +
      "are defined once as theme values, so every page uses the same named colours.",
    related: ["nextjs"],
  },
  {
    id: "recharts",
    term: "Recharts",
    group: "tools",
    toolCard: true,
    short: "A charting library for React: each chart is described as a component and drawn as an image in the browser.",
    long:
      "The bar charts, the accuracy-against-latency scatter plot and the sustained-load lines on this website are " +
      "Recharts charts. Each one shows values exactly as the data files hold them.",
    related: ["nextjs", "log-scale"],
  },
  {
    id: "continuous-integration",
    term: "Continuous integration (CI)",
    aliases: ["CI"],
    group: "hardware",
    short: "Automatic checks that run on every change pushed to the repository, here with GitHub Actions.",
    long:
      "Each push builds the engine, runs its tests, validates the published results against their schemas and " +
      "rebuilds the website’s data and the results tables to confirm they match what is committed. A change that " +
      "breaks any of this shows up as a failed run.",
    related: ["github-actions", "json-schema", "cmake"],
  },
  // ------------------------------------------------------------ how the tools work (terms used on /how-its-built)
  {
    id: "bytecode",
    term: "Bytecode",
    aliases: ["interpreter", "virtual machine"],
    group: "hardware",
    short:
      "A compact, lower-level form of a program that an interpreter (a virtual machine) executes instruction by " +
      "instruction, instead of the processor running it directly.",
    long:
      "Python compiles each source file to bytecode, and the CPython virtual machine executes it one instruction at a " +
      "time. Every instruction carries bookkeeping such as type checks and reference counts, which is why Python " +
      "leaves heavy arithmetic to libraries written in C or C++.",
    related: ["python", "machine-code"],
  },
  {
    id: "machine-code",
    term: "Machine code",
    aliases: ["native code"],
    group: "hardware",
    short: "The instructions a processor executes directly. They are specific to its architecture, such as ARM64 or x64.",
    long:
      "A compiler translates a C++ program into machine code ahead of time, so it runs without an interpreter. The " +
      "same source is compiled separately for each architecture: ARM64 for the benchmark machine, x64 for ordinary PCs.",
    related: ["cpp", "bytecode"],
  },
  {
    id: "raii",
    term: "RAII",
    aliases: ["Resource Acquisition Is Initialization"],
    group: "hardware",
    short:
      "A C++ technique that ties a resource (memory, a file, a loaded library) to an object, so it is released " +
      "automatically when that object goes out of scope.",
    long:
      "The release happens at a known point, when the owning object’s lifetime ends, rather than whenever a garbage " +
      "collector gets to it. The engine holds resources such as ONNX Runtime sessions and loaded libraries this way.",
    related: ["cpp"],
  },
  {
    id: "simd",
    term: "SIMD",
    aliases: ["single instruction, multiple data", "vector instructions"],
    group: "hardware",
    short: "Processor instructions that apply one operation to several numbers at once, held side by side in a wide register.",
    long:
      "Compiled array loops, such as NumPy’s and those of ONNX Runtime’s CPU kernels, use SIMD instructions to process " +
      "several elements per instruction instead of one.",
    related: ["numpy", "compute-kernel"],
  },
  {
    id: "compute-kernel",
    term: "Compute kernel",
    aliases: ["kernel"],
    group: "hardware",
    short: "The compiled routine that carries out one operation, such as a convolution, on one kind of hardware.",
    long:
      "Frameworks and runtimes describe a model as a sequence of operations and run each one by calling a kernel " +
      "written for the device. The same operation can have several kernels, chosen by data type and hardware. (Not " +
      "the operating-system kernel.)",
    related: ["onnx-runtime", "execution-provider", "simd"],
  },
  {
    id: "automatic-differentiation",
    term: "Automatic differentiation",
    aliases: ["autograd", "backpropagation", "gradient"],
    group: "hardware",
    short:
      "Computing how much each weight affects a model’s error, by recording the operations of a forward pass and " +
      "going back through them in reverse.",
    long:
      "Training needs the gradient: for every weight, the direction and size of change that lowers the error. " +
      "Frameworks record each operation as it runs and apply the chain rule backwards through that record (reverse " +
      "mode), which gives every gradient in one backward pass. Only training needs it; running a trained model does not.",
    related: ["pytorch", "tensorflow-keras", "model"],
  },
  {
    id: "protocol-buffers",
    term: "Protocol Buffers",
    aliases: ["protobuf"],
    group: "hardware",
    short: "Google’s compact binary format for structured data, defined by a schema. ONNX files are stored in it.",
    long:
      "A schema names each field and its type, and code generated from it reads and writes the binary form in many " +
      "languages. That is how Python tools and C++ programs read the same model file.",
    related: ["onnx"],
  },
  {
    id: "opset",
    term: "Operator set (opset)",
    aliases: ["opset", "operator"],
    group: "hardware",
    short:
      "A versioned list of the operators an ONNX file may use, with the exact behaviour of each, so every runtime agrees " +
      "on what a file means.",
    long:
      "Every ONNX file declares the opset version it was written for. A runtime that implements that version can run " +
      "the file; a new version may add operators or change their definitions without changing what older files mean.",
    related: ["onnx", "computation-graph"],
  },
  {
    id: "graph-optimization",
    term: "Graph optimization",
    aliases: ["constant folding", "operator fusion"],
    group: "hardware",
    short:
      "Rewriting a model’s graph before running it, without changing what it computes: precomputing constant parts " +
      "and merging operators.",
    long:
      "Constant folding computes, once, any part of the graph that does not depend on the input. Operator fusion " +
      "replaces a chain such as a convolution followed by an activation with one combined operator, which saves " +
      "passes over memory. ONNX Runtime does both when it creates a session.",
    related: ["onnx-runtime", "computation-graph"],
  },
  {
    id: "graph-partitioning",
    term: "Graph partitioning",
    aliases: ["node placement"],
    group: "hardware",
    short:
      "Deciding which execution provider runs each node of a model, by asking the providers in priority order which " +
      "nodes they can take.",
    long:
      "ONNX Runtime offers the graph to each execution provider in turn; a provider such as QNN can claim a connected " +
      "group of nodes and compile it as one unit. Nodes no other provider takes fall to the CPU, unless that fallback " +
      "is disabled, which is what strict mode does.",
    related: ["execution-provider", "strict-mode", "onnx-runtime"],
  },
  {
    id: "test-fixture",
    term: "Test fixture",
    aliases: ["fixture"],
    group: "hardware",
    short:
      "Setup a test needs, such as a temporary directory or prepared input data, provided by the test framework " +
      "instead of being built inside each test.",
    long:
      "pytest gives a fixture to a test whose function has a parameter of the same name, and can clean it up " +
      "afterwards. The Python tests here use fixtures such as temporary directories.",
    related: ["pytest"],
  },
  {
    id: "hydration",
    term: "Hydration",
    group: "hardware",
    short: "The step in which React, in the browser, attaches event handlers and state to HTML that was rendered ahead of time.",
    long:
      "A static site arrives as finished HTML, which shows at once. React then runs the interactive components on that " +
      "HTML, so menus, term pop-ups and chart tooltips start responding without the page being drawn again.",
    related: ["nextjs", "static-export"],
  },
  {
    id: "structural-typing",
    term: "Structural typing",
    group: "hardware",
    short:
      "A type system in which a value fits a type if it has the same shape (the same fields with compatible types), " +
      "whatever the type is called.",
    long:
      "TypeScript checks types this way. The types exist only for the checker: they are removed before the code runs, " +
      "so they cost nothing in the browser.",
    related: ["typescript"],
  },
  {
    id: "design-token",
    term: "Design token",
    aliases: ["theme token"],
    group: "hardware",
    short: "A named design value, such as a colour, that components use instead of a literal value, so it can be changed in one place.",
    long:
      "This site’s colours are CSS variables with a light and a dark value, chosen by the system’s colour-scheme " +
      "setting. Components use only the names.",
    related: ["tailwind-css"],
  },
] as const satisfies readonly EntryShape[];

export type GlossaryId = (typeof ENTRIES)[number]["id"];

export interface GlossaryEntry extends Omit<EntryShape, "id" | "related"> {
  id: GlossaryId;
  related?: readonly GlossaryId[];
}

// A `related` id that is not an entry id is a type error here.
type RelatedId = Extract<(typeof ENTRIES)[number], { related: readonly string[] }>["related"][number];
type UnknownRelatedId = Exclude<RelatedId, GlossaryId>;
const relatedIdsAreEntries: [UnknownRelatedId] extends [never] ? true : { unknownRelatedIds: UnknownRelatedId } =
  true;

export const GLOSSARY: readonly GlossaryEntry[] = ENTRIES;

/** Problems with the glossary: duplicate ids or terms, unknown related ids, self references, empty groups. */
export function glossaryProblems(entries: readonly EntryShape[] = GLOSSARY): string[] {
  const problems: string[] = [];
  const ids = new Set<string>();
  const terms = new Set<string>();
  for (const e of entries) {
    if (ids.has(e.id)) problems.push(`duplicate id ${e.id}`);
    ids.add(e.id);
    const term = e.term.toLowerCase();
    if (terms.has(term)) problems.push(`duplicate term ${e.term}`);
    terms.add(term);
    if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(e.id)) problems.push(`id ${e.id} is not a lowercase slug`);
  }
  for (const e of entries) {
    for (const r of e.related ?? []) {
      if (!ids.has(r)) problems.push(`${e.id}: related id ${r} is not an entry`);
      if (r === e.id) problems.push(`${e.id}: relates to itself`);
    }
  }
  for (const g of GLOSSARY_GROUPS) {
    if (!entries.some((e) => e.group === g.id)) problems.push(`group ${g.id} has no entries`);
  }
  return problems;
}

const problems = glossaryProblems();
if (!relatedIdsAreEntries || problems.length > 0) {
  // Evaluated when a page that uses the glossary is built, so a broken glossary fails the build.
  throw new Error(`glossary: ${problems.join("; ")}`);
}

export function glossaryEntry(id: GlossaryId): GlossaryEntry {
  const entry = GLOSSARY.find((e) => e.id === id);
  if (!entry) throw new Error(`glossary: no entry ${id}`);
  return entry;
}

/** Entries of one group, alphabetical by term. */
export function glossaryGroupEntries(group: GlossaryGroup): GlossaryEntry[] {
  return GLOSSARY.filter((e) => e.group === group).sort((a, b) =>
    a.term.localeCompare(b.term, "en", { sensitivity: "base" }),
  );
}
