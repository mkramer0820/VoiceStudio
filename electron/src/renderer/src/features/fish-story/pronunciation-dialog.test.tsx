import '@testing-library/jest-dom/vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string, o?: object) => (o ? `${key} ${JSON.stringify(o)}` : key) }),
}));
vi.mock('@/lib/api/client', () => ({
  apiFetch: vi.fn(),
  describeError: String,
  apiJson: (path: string) =>
    Promise.resolve(
      path === '/pronunciation/test'
        ? { substituted: 'Nephis.', changed: false, inert_entries: [{ term: 'Nephis', type: 'cmu' }, { term: 'Other', type: 'ipa' }] }
        : [{ id: '1', term: 'Nephis', replacement: 'N EH1 F IH0 S', type: 'cmu', language: '*', enabled: true }],
    ),
}));

import { PronunciationDialog } from './pronunciation-dialog';

afterEach(cleanup);

it('shows the shared dictionary and does not claim a phoneme entry has no match', async () => {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <PronunciationDialog open onOpenChange={() => {}} />
    </QueryClientProvider>,
  );
  expect(await screen.findByText('Nephis → N EH1 F IH0 S')).toBeInTheDocument();
  expect(screen.getByText('fishStory.pronunciation_note')).toBeInTheDocument();
  fireEvent.change(screen.getByPlaceholderText('pronunciation.test_placeholder'), { target: { value: 'Nephis.' } });
  expect(await screen.findByText('pronunciation.test_fish_only {"terms":"Nephis"}')).toBeInTheDocument();
  expect(screen.queryByText('pronunciation.test_nochange')).not.toBeInTheDocument();
});
