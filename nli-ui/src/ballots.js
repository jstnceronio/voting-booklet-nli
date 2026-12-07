export { default as ballots } from '../../src/voting_nli/federal_ballots.json';

export const defaultBallot = '2026-06-14';
export const ballotDateLabels = { de: 'Abstimmungsdatum', fr: 'Date de votation', it: 'Data della votazione', en: 'Ballot date' };

export function formatBallotDate(date, language) {
  return new Intl.DateTimeFormat(language, { dateStyle: 'long', timeZone: 'UTC' }).format(new Date(date));
}

export function ballotDateClaim(date, language) {
  const formatted = formatBallotDate(date, language);
  return {
    de: `Die Abstimmung findet am ${formatted} statt.`,
    fr: `La votation a lieu le ${formatted}.`,
    it: `La votazione si tiene il ${formatted}.`,
    en: `The vote takes place on ${formatted}.`,
  }[language];
}
