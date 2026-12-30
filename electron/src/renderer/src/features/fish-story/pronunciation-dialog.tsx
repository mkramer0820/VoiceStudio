import { useTranslation } from 'react-i18next';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { PronunciationSettings } from '@/features/settings/pronunciation-settings';

/** The app's one pronunciation dictionary (Settings -> Pronunciation), opened from the board, with what Fish does with each entry type. */
export function PronunciationDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t } = useTranslation();
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{t('pronunciation.title')}</DialogTitle>
          <DialogDescription>{t('fishStory.pronunciation_note')}</DialogDescription>
        </DialogHeader>
        <PronunciationSettings />
      </DialogContent>
    </Dialog>
  );
}
