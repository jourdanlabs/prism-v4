import test from 'node:test';
import assert from 'node:assert/strict';
import { ctxLabels } from '../src/kernel/sentences.js';

test('spatial/relational prepositions do not manufacture phantom population labels', () => {
  const s = 'Within the disease group taken alone, learning the first assay outcome tells one nothing further about the second assay outcome beyond group membership, and symmetrically.';
  const labels = ctxLabels(s, new Set(['disease', 'first', 'assay', 'second']));
  assert.equal(labels.has('beyond group'), false);
  assert.equal(labels.has('within group'), false);
  for (const prep of ['beyond', 'within', 'outside', 'across', 'between', 'under', 'over', 'above', 'below', 'without']) {
    const probe = `The measurement applies ${prep} group boundaries.`;
    assert.equal(ctxLabels(probe, new Set()).has(`${prep} group`), false, `unexpected label for ${prep}`);
  }
});

test('genuine stratum modifiers before population nouns remain active', () => {
  assert.equal(ctxLabels('Rates were recorded in the night shift cohort.', new Set()).has('night shift'), true);
  assert.equal(ctxLabels('Only the northern clinic reported this figure.', new Set()).has('northern clinic'), true);
  assert.equal(ctxLabels('Patients from the rural ward showed higher positivity.', new Set()).has('rural ward'), true);
});
