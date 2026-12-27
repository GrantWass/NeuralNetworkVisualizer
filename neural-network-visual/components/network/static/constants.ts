const DATASETS = ["auto_mpg", "iris", "xor", "mnist"];

const ACTIVATION_FUNCTIONS = ["relu", "sigmoid", "tanh", "linear"];

const MAX_HIDDEN_LAYERS = 3;
const MAX_EPOCHS_PER_CLICK = 999;

// MNIST's 784 inputs need wider layers; elsewhere 6 keeps every neuron readable in the diagram
const maxNodes = (dataset: string) => (dataset === "mnist" ? 128 : 6);

// XOR: tanh avoids sigmoid's vanishing gradients (max derivative 0.25) without dying ReLU risk on 4 samples
// MNIST: larger hidden layers to handle 784 inputs; smaller LR for stability
const DATASET_DEFAULTS: Record<string, { hiddenLayers: number[]; activations: string[]; learningRate: number }> = {
  auto_mpg: { hiddenLayers: [4, 4], activations: ["relu", "relu"], learningRate: 0.1 },
  iris: { hiddenLayers: [4, 4], activations: ["relu", "relu"], learningRate: 0.1 },
  xor: { hiddenLayers: [4, 4], activations: ["tanh", "tanh"], learningRate: 0.3 },
  mnist: { hiddenLayers: [12, 10], activations: ["relu", "relu"], learningRate: 0.05 },
};

const DATASET_INPUT_FEATURES: { [key: string]: string[] } = {
  auto_mpg: [
    "Displacement",
    "Horsepower",
    "Weight",
    "Acceleration"
  ],
  iris: [
    "Sepal length",
    "Sepal width",
    "Petal length",
    "Petal width"
  ],
  xor: ["A", "B"]
};

const DATASET_INPUT_FEATURES_SHORT: { [key: string]: string[] } = {
  auto_mpg: [
    "Displacement",
    "Horsepower",
    "Weight",
    "Acceleration"
  ],
  iris: [
    "Sepal length",
    "Sepal width",
    "Petal length",
    "Petal width"
  ],
  xor: ["A", "B"]
};


export {
  DATASETS,
  ACTIVATION_FUNCTIONS,
  DATASET_DEFAULTS,
  DATASET_INPUT_FEATURES,
  DATASET_INPUT_FEATURES_SHORT,
  MAX_EPOCHS_PER_CLICK,
  MAX_HIDDEN_LAYERS,
  maxNodes,
};
