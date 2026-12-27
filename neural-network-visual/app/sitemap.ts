import type { MetadataRoute } from 'next'

export default function sitemap(): MetadataRoute.Sitemap {
  const updated = new Date('2026-12-27')
  return [
    {
      url: 'https://www.nn-visual.com',
      lastModified: updated,
      changeFrequency: 'weekly',
      priority: 1,
    },
    {
      url: 'https://www.nn-visual.com/attention',
      lastModified: updated,
      changeFrequency: 'weekly',
      priority: 0.8,
    },
    {
      url: 'https://www.nn-visual.com/transformers',
      lastModified: updated,
      changeFrequency: 'weekly',
      priority: 0.8,
    },
    {
      url: 'https://www.nn-visual.com/cnn',
      lastModified: updated,
      changeFrequency: 'weekly',
      priority: 0.8,
    },
    {
      url: 'https://www.nn-visual.com/diagram',
      lastModified: updated,
      changeFrequency: 'monthly',
      priority: 0.7,
    },
    {
      url: 'https://www.nn-visual.com/teach',
      lastModified: updated,
      changeFrequency: 'monthly',
      priority: 0.7,
    },
    {
      url: 'https://www.nn-visual.com/teach/worksheet',
      lastModified: updated,
      changeFrequency: 'monthly',
      priority: 0.6,
    },
    {
      url: 'https://www.nn-visual.com/about',
      lastModified: new Date('2026-05-21'),
      changeFrequency: 'monthly',
      priority: 0.5,
    },
  ]
}
