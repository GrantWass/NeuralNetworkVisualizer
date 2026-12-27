import type { Metadata } from "next";
import Image from "next/image";
import Link from "next/link";
import { JsonLd } from "@/components/JsonLd";
import { FaqSection, type FaqItem } from "@/components/FaqSection";

const TITLE = "Neural Network Diagram & Animation: Labeled, Free SVG";
const DESCRIPTION =
  "Labeled neural network diagram showing input, hidden and output layers, weights and activations, plus an animated forward pass. Free SVG download.";

export const metadata: Metadata = {
  title: { absolute: TITLE },
  description: DESCRIPTION,
  alternates: { canonical: "https://www.nn-visual.com/diagram" },
  openGraph: {
    title: TITLE,
    description: DESCRIPTION,
    url: "https://www.nn-visual.com/diagram",
  },
};

const DIAGRAM_FAQS: readonly FaqItem[] = [
  {
    question: "What is the difference between a neural network diagram and a CNN diagram?",
    answer:
      "A fully connected neural network diagram links every neuron in one layer to every neuron in the next. A convolutional neural network (CNN) instead slides small filters over an image to build feature maps; the CNN visualization shows convolution, ReLU and max pooling step by step.",
  },
  {
    question: "Can I make my own neural network diagram?",
    answer:
      "Yes. Use the free neural network simulator to add hidden layers, change the number of neurons on each layer, and pick activation functions. The graph on the main page redraws to match your architecture as you edit it.",
  },
];

const learningResourceLd = {
  "@context": "https://schema.org",
  "@type": "LearningResource",
  name: "Neural Network Diagram — Layers, Weights and Activations",
  description: DESCRIPTION,
  url: "https://www.nn-visual.com/diagram",
  learningResourceType: "Diagram",
  educationalLevel: "Undergraduate",
  teaches: [
    "Neural network diagram",
    "Input, hidden and output layers",
    "Weights and biases",
    "Activation functions",
    "Forward propagation",
    "Backpropagation",
  ],
  audience: {
    "@type": "EducationalAudience",
    educationalRole: "student",
  },
  isAccessibleForFree: true,
  inLanguage: "en",
  author: {
    "@type": "Person",
    name: "Grant Wasserman",
    url: "https://grantwasserman.com",
  },
};

const articleLd = {
  "@context": "https://schema.org",
  "@type": "Article",
  headline: "Neural Network Diagram: Layers, Weights and Activations Explained",
  description: DESCRIPTION,
  url: "https://www.nn-visual.com/diagram",
  image: "https://www.nn-visual.com/neural-network-diagram.svg",
  author: {
    "@type": "Person",
    name: "Grant Wasserman",
    url: "https://grantwasserman.com",
  },
  publisher: {
    "@type": "Person",
    name: "Grant Wasserman",
  },
  datePublished: "2026-12-27",
  dateModified: "2026-12-27",
};

const stepCards = [
  {
    title: "1 · Forward propagation",
    body: "Inputs flow left to right. Every neuron multiplies its incoming values by its weights, adds a bias, and passes the result through an activation function such as ReLU or sigmoid.",
  },
  {
    title: "2 · Loss calculation",
    body: "The output layer produces a prediction, and a loss function measures how far that prediction is from the true target — for example mean squared error for regression or cross-entropy for classification.",
  },
  {
    title: "3 · Backpropagation",
    body: "The chain rule sends the error signal backward through the network. Each weight receives a gradient that says how much the loss would change if that weight moved slightly.",
  },
  {
    title: "4 · Gradient descent update",
    body: "Every weight and bias takes a small step in the direction that reduces the loss. Repeating the loop over many examples is what makes a neural network learn.",
  },
];

export default function DiagramPage() {
  return (
    <div className="relative mx-auto max-w-6xl p-4">
      <JsonLd data={learningResourceLd} />
      <JsonLd data={articleLd} />

      <header className="mb-6 mt-4 space-y-4 border-b border-border pb-6">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-widest text-indigo-600 dark:text-indigo-400">
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-indigo-500" />
          Diagram &amp; Explainer
        </span>
        <h1 className="text-3xl font-bold tracking-tight">Neural Network Diagram</h1>
        <p className="max-w-2xl leading-relaxed text-muted-foreground">
          A labeled diagram of a fully connected network, with an animated version below. Free to
          download for slides and notes.
        </p>
      </header>

      <figure className="space-y-2">
        <Image
          src="/neural-network-diagram.svg"
          alt="Neural network diagram showing an input layer of four features, two hidden layers with five and four neurons, and an output layer with two predictions. Solid indigo lines are positive weights and dashed orange lines are negative weights."
          width={1200}
          height={760}
          unoptimized
          priority
          className="h-auto w-full rounded-xl border border-border bg-card"
        />
        <figcaption className="max-w-3xl text-xs text-muted-foreground">
          Neural network diagram of a fully connected network. Download the{" "}
          <a
            href="/neural-network-diagram.svg"
            download
            className="text-indigo-600 underline underline-offset-2 hover:text-indigo-800 dark:text-indigo-400 dark:hover:text-indigo-300"
          >
            annotated neural network diagram (SVG)
          </a>{" "}
          for slides, notes or classroom handouts.
        </figcaption>
      </figure>

      <section className="mt-10 space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight">How to Read the Diagram</h2>
        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-2 rounded-lg border border-border bg-card p-4">
            <h3 className="font-semibold">Input layer</h3>
            <p className="text-sm leading-relaxed text-muted-foreground">
              The blue neurons on the left hold the raw features for one example — four numbers,
              labelled x₁ to x₄. Depending on the dataset these could be petal measurements, pixel
              intensities or any other numeric input. No computation happens here; the input layer
              simply passes values to the next layer.
            </p>
          </div>
          <div className="space-y-2 rounded-lg border border-border bg-card p-4">
            <h3 className="font-semibold">Hidden layers</h3>
            <p className="text-sm leading-relaxed text-muted-foreground">
              Hidden neurons combine the inputs in different ways. Each one computes a weighted sum of
              its inputs, adds a bias, and applies a non-linear activation function. With two hidden
              layers, early neurons can detect simple patterns and later neurons can combine them
              into more abstract features.
            </p>
          </div>
          <div className="space-y-2 rounded-lg border border-border bg-card p-4">
            <h3 className="font-semibold">Weights and connections</h3>
            <p className="text-sm leading-relaxed text-muted-foreground">
              Every line between layers is a learnable weight. In this diagram, solid indigo lines
              are positive weights that amplify a signal, and dashed orange lines are negative
              weights that suppress it. Thicker, more opaque lines represent stronger weights.
            </p>
          </div>
          <div className="space-y-2 rounded-lg border border-border bg-card p-4">
            <h3 className="font-semibold">Biases and activations</h3>
            <p className="text-sm leading-relaxed text-muted-foreground">
              A bias is an extra number added to each neuron&apos;s weighted sum, letting the neuron
              fire even when all inputs are zero. The activation function then decides how strongly
              the neuron responds — ReLU keeps positive values, sigmoid and tanh squash values into a
              fixed range, and softmax turns output scores into probabilities.
            </p>
          </div>
          <div className="space-y-2 rounded-lg border border-border bg-card p-4 md:col-span-2">
            <h3 className="font-semibold">Output layer</h3>
            <p className="text-sm leading-relaxed text-muted-foreground">
              The green neurons on the right produce the prediction, labelled ŷ₁ and ŷ₂. For a
              classification task, each output neuron often represents one class and the loss
              compares its probability with the correct label.
            </p>
          </div>
        </div>
      </section>

      <section className="mt-10 space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight">What Happens During Training</h2>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          A neural network starts with random weights, so its first predictions are meaningless.
          Training repeats four steps until the weights encode the patterns in the data:
        </p>
        <div className="grid gap-4 md:grid-cols-2">
          {stepCards.map((card) => (
            <div key={card.title} className="space-y-2 rounded-lg border border-border bg-card p-4">
              <h3 className="font-semibold">{card.title}</h3>
              <p className="text-sm leading-relaxed text-muted-foreground">{card.body}</p>
            </div>
          ))}
        </div>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          To see those four steps run on a real network, open the{" "}
          <Link href="/" className="underline underline-offset-4 hover:text-foreground">
            neural network simulator
          </Link>{" "}
          and train it on XOR, Iris, Auto MPG or MNIST.
        </p>
      </section>

      <section className="mt-10 space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight">Neural Network Animation: Watch the Forward Pass</h2>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          Signals travel from the input layer through the hidden layer to the output. This forward pass
          produces every prediction.
        </p>
        <figure className="space-y-2">
          <Image
            src="/neural-network-animation.svg"
            alt="Animated neural network diagram: signal pulses travel from three input neurons through four hidden neurons to two output neurons."
            width={800}
            height={380}
            unoptimized
            className="h-auto w-full max-w-3xl rounded-xl border border-border bg-card"
          />
          <figcaption className="max-w-3xl text-xs text-muted-foreground">
            Animated neural network forward pass. Three inputs feed a hidden layer of four neurons,
            which feed two output predictions.
          </figcaption>
        </figure>
      </section>

      <FaqSection
        title="Common Questions"
        items={DIAGRAM_FAQS}
        id="diagram-faq"
      />

      <section className="mt-10 space-y-3 border-t border-border pt-6">
        <h2 className="text-base font-semibold uppercase tracking-wide text-muted-foreground">
          Keep exploring
        </h2>
        <p className="text-muted-foreground">
          <Link href="/" className="underline underline-offset-4 hover:text-foreground">
            Neural network simulator
          </Link>{" "}
          ·{" "}
          <Link href="/cnn" className="underline underline-offset-4 hover:text-foreground">
            CNN visualization
          </Link>{" "}
          ·{" "}
          <Link href="/attention" className="underline underline-offset-4 hover:text-foreground">
            Self-attention visualization
          </Link>{" "}
          ·{" "}
          <Link href="/transformers" className="underline underline-offset-4 hover:text-foreground">
            Transformer architecture visualization
          </Link>
        </p>
      </section>
    </div>
  );
}
