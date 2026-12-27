import type { NetworkSetup } from "@/components/network/lib/setupLink";

export interface Exercise {
  title: string;
  minutes: number;
  question: string;
  setups: { label: string; setup: NetworkSetup }[];
  steps: string;
  /** What students write down for each network on the worksheet. */
  record: string[];
  /** The worksheet's closing question. `why` answers it, for the teacher. */
  explain: string;
  /** Figures come from running each setup on the site's own training code from many random starts. */
  expect: string;
  why: string;
}

const same = (activation: string, layers: number[]) => layers.map(() => activation);

function setup(
  dataset: string,
  hiddenLayers: number[],
  activation: string,
  learningRate: number,
  epochs: number,
): NetworkSetup {
  return { dataset, hiddenLayers, activations: same(activation, hiddenLayers), learningRate, epochs };
}

export const EXERCISES: readonly Exercise[] = [
  {
    title: "Why networks need activation functions",
    minutes: 10,
    question: "Two networks, each with four hidden neurons. Which one can learn XOR?",
    setups: [
      { label: "Linear", setup: setup("xor", [4], "linear", 0.3, 250) },
      { label: "Tanh", setup: setup("xor", [4], "tanh", 0.3, 250) },
    ],
    steps: "Initialize the linear network and train it a few times, then do the same with tanh. Compare the decision boundaries.",
    record: ["Epochs", "Accuracy", "Boundary: straight or bent?"],
    explain: "Would adding more linear layers help? Why or why not?",
    expect:
      "The linear network never gets all four points right: 0 of 60 test runs. Tanh solved it in 58 of 60, usually within a few hundred epochs.",
    why: "Stacked linear layers are still one linear function, so the boundary stays a straight line. XOR needs a bent one.",
  },
  {
    title: "What the learning rate does",
    minutes: 10,
    question: "Same network, same data, same 100 epochs. How much does step size matter?",
    setups: [
      { label: "Rate 0.01", setup: setup("iris", [4], "tanh", 0.01, 100) },
      { label: "Rate 0.5", setup: setup("iris", [4], "tanh", 0.5, 100) },
    ],
    steps: "Train each network once and compare the loss curves.",
    record: ["Loss", "Accuracy"],
    explain: "Why does one network learn so much faster than the other?",
    expect: "After 100 epochs, expect roughly 72% training accuracy at 0.01 and 98% at 0.5.",
    why: "Each update is the gradient times the learning rate. Small steps head the right way but need far more epochs.",
  },
  {
    title: "Why deeper isn't always better",
    minutes: 10,
    question: "Two deep networks that differ only in activation function. Which one learns faster?",
    setups: [
      { label: "Three sigmoid layers", setup: setup("iris", [6, 6, 6], "sigmoid", 0.1, 1) },
      { label: "Three tanh layers", setup: setup("iris", [6, 6, 6], "tanh", 0.1, 1) },
    ],
    steps: "Train each network for one epoch. Click a few weights near the input and near the output, and compare their gradients, shown as “Last dW”. Then set Epochs / click to 300 and train again.",
    record: ["Gradient near input", "Gradient near output", "Accuracy at the end"],
    explain: "Why are the gradients near the input so different in the two networks?",
    expect:
      "After one epoch, sigmoid's gradients near the input are typically 50 times smaller than near the output. Tanh's are only about 2 times smaller. After 300 more, sigmoid is usually still near 38% (always guessing one species) and tanh is near 98%.",
    why: "Sigmoid's slope is never above 0.25, so the gradient shrinks at every layer on the way back. This is the vanishing gradient problem.",
  },
  {
    title: "Capacity and generalization",
    minutes: 15,
    question: "How many hidden neurons does it take to read handwriting?",
    setups: [
      { label: "4 neurons", setup: setup("mnist", [4], "relu", 0.5, 50) },
      { label: "32 neurons", setup: setup("mnist", [32], "relu", 0.5, 50) },
    ],
    steps: "Train each network twice, for 100 epochs in total. Compare the training and test curves, then draw your own digit.",
    record: ["Training accuracy", "Test accuracy", "Read my digit?"],
    explain: "What does the gap between training and test accuracy tell you?",
    expect:
      "Four neurons land anywhere from 25% to 65%. Thirty-two reach about 95% on training images but only 90% on test images.",
    why: "More neurons can represent more shapes. The gap between training and test accuracy is overfitting.",
  },
];
