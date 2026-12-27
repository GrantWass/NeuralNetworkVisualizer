import type { Metadata } from "next";
import { JsonLd } from "@/components/JsonLd";
import TransformersClient from "./TransformersClient";

const TITLE = "Transformer Visualization: Interactive GPT-2 Architecture";
const DESCRIPTION =
  "Interactive transformer visualization: trace tokens through embeddings, multi-head attention and feed-forward blocks, with real GPT-2 predictions.";

export const metadata: Metadata = {
  title: { absolute: TITLE },
  description: DESCRIPTION,
  alternates: { canonical: "https://www.nn-visual.com/transformers" },
  openGraph: {
    title: TITLE,
    description: DESCRIPTION,
    url: "https://www.nn-visual.com/transformers",
  },
};

const learningResourceLd = {
  "@context": "https://schema.org",
  "@type": "LearningResource",
  name: "Transformer Architecture Visualization — Interactive GPT-2 & BERT Diagram",
  description:
    "An interactive transformer visualization with a full architecture diagram and real GPT-2 attention weights. Explore embeddings, multi-head self-attention, feed-forward blocks, residual connections and output distributions for GPT and BERT.",
  url: "https://www.nn-visual.com/transformers",
  learningResourceType: "Interactive simulation",
  educationalLevel: "Undergraduate",
  teaches: [
    "Transformer architecture",
    "Transformer architecture diagram",
    "Self-attention",
    "Multi-head attention",
    "Encoder vs. Decoder",
    "GPT",
    "BERT",
    "Embeddings",
    "Feed-forward networks",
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
  headline: "Transformer Architecture Visualization: How Transformers Work",
  description:
    "A visual walkthrough of the transformer — the architecture behind GPT, Claude, and BERT. Includes an interactive pipeline diagram, an annotated architecture diagram, and real attention weights.",
  url: "https://www.nn-visual.com/transformers",
  author: {
    "@type": "Person",
    name: "Grant Wasserman",
    url: "https://grantwasserman.com",
  },
  publisher: {
    "@type": "Person",
    name: "Grant Wasserman",
  },
  datePublished: "2026-05-19",
  dateModified: "2026-12-27",
};

export default function TransformersPage() {
  return (
    <>
      <JsonLd data={learningResourceLd} />
      <JsonLd data={articleLd} />
      <TransformersClient />
    </>
  );
}
