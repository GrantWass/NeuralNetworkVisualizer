import type { FaqItem } from "@/components/FaqSection";

export const TRANSFORMER_FAQS: readonly FaqItem[] = [
  {
    question: "What is the difference between self-attention and multi-head attention?",
    answer:
      "Self-attention lets every token in a sequence compare itself with every other token and build a weighted summary of their values. Multi-head attention runs several of those attention operations in parallel with different learned projections, so different heads can track different relationships such as word order, syntax or coreference.",
  },
  {
    question: "How is a transformer related to a neural network?",
    answer:
      "A transformer is a neural network architecture built from attention layers and feed-forward networks. To see how ordinary neural network layers learn their weights through backpropagation and gradient descent, try the interactive neural network simulator on the home page.",
  },
];
