import type { Metadata } from "next";
import { JsonLd } from "@/components/JsonLd";
import CnnVizClient from "./CnnVizClient";

const TITLE = "CNN Visualization: Interactive Convolution & Feature Maps";
const DESCRIPTION =
  "Interactive CNN visualization: move a filter over an image to build a feature map, then apply ReLU and max pooling. See how convolutional neural networks work.";

export const metadata: Metadata = {
  title: { absolute: TITLE },
  description: DESCRIPTION,
  alternates: { canonical: "https://www.nn-visual.com/cnn" },
  openGraph: {
    title: TITLE,
    description: DESCRIPTION,
    url: "https://www.nn-visual.com/cnn",
  },
};

const learningResourceLd = {
  "@context": "https://schema.org",
  "@type": "LearningResource",
  name: "CNN Visualization — Interactive Convolution, ReLU and Max Pooling",
  description: DESCRIPTION,
  url: "https://www.nn-visual.com/cnn",
  learningResourceType: "Interactive simulation",
  educationalLevel: "Undergraduate",
  teaches: [
    "Convolutional neural networks",
    "Convolution",
    "Feature maps",
    "ReLU activation",
    "Max pooling",
    "CNN architecture",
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
  headline: "CNN Visualization: Convolution, ReLU and Feature Maps Explained",
  description: DESCRIPTION,
  url: "https://www.nn-visual.com/cnn",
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

export default function CnnPage() {
  return (
    <>
      <JsonLd data={learningResourceLd} />
      <JsonLd data={articleLd} />
      <CnnVizClient />
    </>
  );
}
