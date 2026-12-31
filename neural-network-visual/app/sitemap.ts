import type { MetadataRoute } from 'next'

export default function sitemap(): MetadataRoute.Sitemap {
  return [
    {
      url: 'https://www.nn-visual.com',
      lastModified: new Date('2026-12-31'),
      changeFrequency: 'weekly',
      priority: 1,
    },
    {
      url: 'https://www.nn-visual.com/attention',
      lastModified: new Date('2026-12-30'),
      changeFrequency: 'weekly',
      priority: 0.8,
    },
    {
      url: 'https://www.nn-visual.com/transformers',
      lastModified: new Date('2026-12-30'),
      changeFrequency: 'weekly',
      priority: 0.8,
    },
    {
      url: 'https://www.nn-visual.com/cnn',
      lastModified: new Date('2026-12-31'),
      changeFrequency: 'weekly',
      priority: 0.8,
    },
    {
      url: 'https://www.nn-visual.com/diagram',
      lastModified: new Date('2026-12-27'),
      changeFrequency: 'monthly',
      priority: 0.7,
    },
    {
      url: 'https://www.nn-visual.com/teach',
      lastModified: new Date('2026-12-27'),
      changeFrequency: 'monthly',
      priority: 0.7,
    },
    {
      url: 'https://www.nn-visual.com/teach/worksheet',
      lastModified: new Date('2026-12-27'),
      changeFrequency: 'monthly',
      priority: 0.6,
    },
    {
      url: 'https://www.nn-visual.com/about',
      lastModified: new Date('2026-12-27'),
      changeFrequency: 'monthly',
      priority: 0.5,
    },
  ]
}
