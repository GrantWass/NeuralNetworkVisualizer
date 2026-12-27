import type { FaqItem } from "@/components/FaqSection";

export const CNN_FAQS: readonly FaqItem[] = [
  {
    question: "What is a feature map in a CNN?",
    answer:
      "A feature map is the output grid produced when a filter (kernel) slides over an input image. Each cell is the sum of products between the kernel and the patch it covers, so bright or strongly coloured cells mark where that pattern appears.",
  },
  {
    question: "What is the difference between a CNN and a fully connected network?",
    answer:
      "A fully connected network connects every neuron to every neuron in the previous layer. A CNN reuses the same small filter across the whole image, which is far more efficient for images and captures local patterns such as edges and textures.",
  },
];
