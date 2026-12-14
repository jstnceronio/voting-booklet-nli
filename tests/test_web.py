"""Exercise the local API over HTTP with model/speech calls mocked."""

import hashlib
import http.client
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from unittest.mock import ANY, patch

from pydantic import ValidationError
import pymupdf

from voting_nli.cases import Passage
from voting_nli.model import ModelTimeoutError
from voting_nli.web import BALLOTS, CLAIM_TIMEOUT_MESSAGE, Handler, Jobs, PROPOSALS


class WebTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pdf = self.root / 'source.pdf'
        with pymupdf.open() as document:
            document.new_page().insert_text((40, 60), 'Die Kosten steigen.')
            document.save(self.pdf)
        pdf = patch('voting_nli.web.PDF', self.pdf)
        pdf.start()
        self.addCleanup(pdf.stop)
        self.jobs = Jobs(self.root)
        for name in ('Settings', 'SpeechSettings', 'Model'):
            context = patch(f'voting_nli.web.{name}')
            context.start()
            self.addCleanup(context.stop)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, jobs=self.jobs))
        threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, *, headers=None, raw=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        payload = raw if raw is not None else json.dumps(body).encode() if body is not None else None
        connection.request(method, path, payload, headers or {'Content-Type': 'application/json'})
        response = connection.getresponse()
        data = response.read()
        status = response.status
        content_type = response.getheader('Content-Type')
        connection.close()
        return status, json.loads(data) if data and content_type and content_type.startswith('application/json') else data

    def wait(self, job_id):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            job = self.jobs.snapshot(job_id)
            if job['status'] not in {'queued', 'running'}:
                return job
            time.sleep(0.005)
        self.fail('Job did not complete')

    def test_claim_uses_real_checker_with_selected_proposal_and_returns_evidence(self):
        result = {'label': 2, 'label_name': 'contradiction', 'evidence': [{'page': 7, 'text': 'Source'}], 'metrics': {}}
        with patch('voting_nli.web.check_booklet', return_value=result) as check:
            status, job = self.request('POST', '/api/check', {'claim': 'A claim', 'vote': PROPOSALS[1]})
            self.assertEqual(status, 202)
            self.assertEqual(self.wait(job['id'])['result'], result)
            check.assert_called_once()
            self.assertEqual(check.call_args.args[1], 'A claim')
            self.assertEqual(check.call_args.kwargs, {'vote': PROPOSALS[1], 'model': ANY})
            self.assertEqual(self.request('GET', f"/api/jobs/{job['id']}")[1]['result'], result)

    def test_claim_can_add_retrieved_citation_and_reuse_retriever(self):
        citation = 'Die Kosten steigen ab Juni.'
        with pymupdf.open() as document:
            document.new_page().insert_text((40, 60), 'Die Kosten steigen.')
            document.new_page().insert_text((40, 60), citation)
            document.save(self.pdf)
        payload = {'claim': 'Die Kosten steigen.', 'vote': PROPOSALS[0], 'evidence_rag': True}
        metrics = {'input_tokens': 100, 'output_tokens': 2, 'inference_time_ms': 5}
        with patch('voting_nli.web.LocalEvidenceRetriever') as retriever, patch('voting_nli.web.Model') as model:
            retriever.return_value.retrieve.return_value = [Passage('p2:0/0-27', 2, citation)]
            model.return_value.get_response.side_effect = [
                ('0', metrics), ('["p1:0"]', metrics), ('{"id":"p2:0/0-27"}', metrics),
            ] * 2
            for _ in range(2):
                status, job = self.request('POST', '/api/check', payload)
                self.assertEqual(status, 202)
                self.assertTrue(job['evidence_rag'])
                done = self.wait(job['id'])
                self.assertEqual(done['status'], 'complete')
                self.assertEqual(done['result']['label'], 0)
                self.assertEqual(done['result']['evidence_rag'], 'selected')
                self.assertEqual(done['result']['evidence'][-1], {'page': 2, 'text': citation})
            retriever.assert_called_once()
            self.assertEqual(retriever.return_value.retrieve.call_count, 2)
            self.assertTrue(all(call.kwargs['timeout_seconds'] == 120 and call.kwargs['max_retries'] == 0
                                for call in model.call_args_list))
        restored = Jobs(self.root).snapshot(job['id'])
        self.assertEqual(restored['result'], done['result'])
        self.assertTrue(restored['evidence_rag'])
        status, highlighted = self.request('GET', f"/api/jobs/{job['id']}/highlights")
        self.assertEqual(status, 200)
        self.assertEqual(highlighted['evidence'][-1]['page'], 2)
        self.assertTrue(highlighted['evidence'][-1]['rects'])

    def test_retrieval_first_checks_only_the_selected_excerpts(self):
        citation = 'Die Kosten steigen ab Juni.'
        with pymupdf.open() as document:
            document.new_page().insert_text((40, 60), 'First page omitted from the shortlist.')
            document.new_page().insert_text((40, 60), citation)
            document.save(self.pdf)
        metrics = {'input_tokens': 100, 'output_tokens': 2, 'inference_time_ms': 5}
        with patch('voting_nli.web.LocalEvidenceRetriever') as retriever, patch('voting_nli.web.Model') as model:
            retriever.return_value.retrieve.return_value = [Passage('p2:0/0-27', 2, citation)]
            model.return_value.get_response.return_value = '{"label":0,"passage_ids":["p2:0/0-27"]}', metrics
            status, job = self.request('POST', '/api/check', {
                'claim': 'Die Kosten steigen.', 'vote': PROPOSALS[0], 'booklet_mode': 'retrieval-first',
            })
            self.assertEqual(status, 202)
            done = self.wait(job['id'])
            self.assertEqual(done['booklet_mode'], 'retrieval-first')
            self.assertEqual(done['result']['label'], 0)
            self.assertEqual(done['result']['evidence'], [{'page': 2, 'text': citation}])
            model.return_value.get_response.assert_called_once()
            call = model.return_value.get_response.call_args
            self.assertEqual(call.kwargs['stage'], 'retrieval-first NLI')
            self.assertIn(citation, call.args[0])
            self.assertNotIn('First page omitted', call.args[0])
        self.assertEqual(Jobs(self.root).snapshot(job['id'])['booklet_mode'], 'retrieval-first')

    def test_unavailable_retrieval_keeps_completed_scoped_result(self):
        metrics = {'input_tokens': 100, 'output_tokens': 2, 'inference_time_ms': 5}
        with patch('voting_nli.web.LocalEvidenceRetriever', side_effect=OSError('private model path')), \
                patch('voting_nli.web.Model') as model, self.assertLogs(level='WARNING'):
            model.return_value.get_response.side_effect = [('0', metrics), ('["p1:0"]', metrics)]
            status, job = self.request('POST', '/api/check', {
                'claim': 'Die Kosten steigen.', 'vote': PROPOSALS[0], 'evidence_rag': True,
            })
            self.assertEqual(status, 202)
            done = self.wait(job['id'])
        self.assertEqual(done['status'], 'complete')
        self.assertEqual(done['result']['evidence_rag'], 'unavailable')
        self.assertEqual(done['result']['label'], 0)
        self.assertIn('Die Kosten steigen.', done['result']['evidence'][0]['text'])
        self.assertNotIn('private model path', json.dumps(done))

    def test_apertus_timeout_records_stage_without_retries_or_error_details(self):
        error = ModelTimeoutError('evidence selection', 'ReadTimeout', 'private provider detail')
        with patch('voting_nli.web.check_booklet', side_effect=error), patch('voting_nli.web.Model') as model, self.assertLogs(level='WARNING'):
            _, job = self.request('POST', '/api/check', {'claim': 'A claim', 'vote': PROPOSALS[0]})
            done = self.wait(job['id'])
        self.assertEqual(model.call_args.kwargs['timeout_seconds'], 60)
        self.assertEqual(model.call_args.kwargs['max_retries'], 0)
        self.assertEqual(done['status'], 'failed')
        self.assertEqual(done['error'], CLAIM_TIMEOUT_MESSAGE)
        self.assertEqual(done['timeout_stage'], 'evidence selection')
        self.assertEqual(done['timeout_cause'], 'ReadTimeout')
        self.assertNotIn('private provider detail', json.dumps(done))

    def test_claim_deadline_publishes_final_result_even_if_worker_keeps_running(self):
        result = {'label': 0, 'evidence': [{'page': 1, 'text': 'Die Kosten steigen.'}]}
        for rag in (False, True):
            with self.subTest(evidence_rag=rag):
                release, started, finished = (threading.Event() for _ in range(3))
                run_job = self.jobs._run

                def track_job(*args):
                    try:
                        run_job(*args)
                    finally:
                        finished.set()

                def slow_check(*args, **options):
                    if rag:
                        options['on_scoped_result'](result)
                    started.set()
                    release.wait(3)
                    return {'label': 2, 'evidence': []}

                with (
                    patch.object(self.jobs, '_run', side_effect=track_job),
                    patch('voting_nli.web.claim_timeout_limits', return_value=(0.2, 0.1)),
                    patch('voting_nli.web.check_booklet', side_effect=slow_check),
                    self.assertLogs(level='WARNING'),
                ):
                    try:
                        status, job = self.request('POST', '/api/check', {
                            'claim': 'Die Kosten steigen.', 'vote': PROPOSALS[0], 'evidence_rag': rag,
                        })
                        self.assertEqual(status, 202)
                        self.assertTrue(started.wait(1))
                        done = self.wait(job['id'])
                        self.assertFalse(finished.is_set())
                        self.assertEqual(done['timeout_cause'], 'deadline')
                        if rag:
                            self.assertEqual(done['status'], 'complete')
                            self.assertEqual(done['result'], {**result, 'evidence_rag': 'selection_error'})
                        else:
                            self.assertEqual(done['status'], 'failed')
                            self.assertEqual(done['error'], CLAIM_TIMEOUT_MESSAGE)
                    finally:
                        release.set()
                        self.assertTrue(finished.wait(1))
                self.assertEqual(self.jobs.snapshot(job['id']), done)

    def test_localized_claim_uses_the_same_booklet_for_check_and_highlight(self):
        ballot_date = '2026-09-27'
        pdf = self.pdf.with_name('2026_09_27_fr.pdf')
        claim = 'Les coûts augmentent.'
        with pymupdf.open() as document:
            document.new_page().insert_text((40, 60), claim)
            document.save(pdf)
        vote = next(iter(BALLOTS[ballot_date]['fr']['proposals']))
        result = {'label': 0, 'evidence': [{'page': 1, 'text': claim}]}
        with patch('voting_nli.web.check_booklet', return_value=result) as check:
            status, job = self.request('POST', '/api/check', {
                'claim': claim, 'vote': vote, 'language': 'fr', 'ballot_date': ballot_date,
            })
            self.assertEqual(status, 202)
            self.assertEqual(self.wait(job['id'])['language'], 'fr')
            check.assert_called_once_with(pdf, claim, vote=vote, model=ANY)
        restored = Jobs(self.root)
        self.assertEqual(restored.snapshot(job['id'])['language'], 'fr')
        self.assertEqual(restored.snapshot(job['id'])['ballot_date'], ballot_date)
        self.assertTrue(restored.highlights(job['id'])['evidence'][0]['rects'])
        self.assertTrue(self.request('GET', f'/api/jobs?language=fr&ballot_date={ballot_date}')[1]['configuration']['check_ready'])
        self.assertFalse(self.request('GET', '/api/jobs?language=fr')[1]['configuration']['check_ready'])
        self.assertEqual(self.request('POST', '/api/check', {'claim': claim, 'vote': vote, 'language': 'fr'})[0], 400)
        self.assertEqual(self.request('POST', '/api/check', {'claim': claim, 'vote': vote, 'language': '../fr'})[0], 400)

    def test_coverage_checks_source_then_matches_verified_claims_and_restores_result(self):
        directory = self.root / ('a' * 32)
        directory.mkdir()
        state = {'vote': PROPOSALS[0], 'stage': 'complete', 'result': {'review_status': 'partial'}}
        pipeline = directory / 'pipeline.json'
        pipeline.write_text(json.dumps(state))
        self.jobs.jobs.update(Jobs(self.root).jobs)
        endpoint = f'/api/jobs/{directory.name}/coverage'
        self.assertEqual(self.request('POST', endpoint, {})[0], 409)
        state['result']['review_status'] = 'complete'
        pipeline.write_text(json.dumps(state))
        (directory / 'draft.json').write_bytes(b'{}')
        claims = [
            {'id': 'c1', 'turn_id': 't1', 'text': 'Kosten steigen.', 'label': 0, 'evidence': [{'page': 1}]},
            {'id': 'c2', 'turn_id': 't2', 'text': 'Unverified sentence.', 'label': 1, 'evidence': []},
        ]
        with pymupdf.open() as document:
            for _ in range(23):
                document.new_page()
            document[5].insert_text((40, 60), 'Unrelated proposal.')
            page = document[3]
            page.insert_text((40, 60), 'Die Kosten steigen.')
            page.insert_text((40, 140), 'Ausnahmen sind vorgesehen.')
            document.save(self.pdf)
        (directory / 'review.json').write_text(json.dumps({
            'status': 'complete', 'vote': PROPOSALS[0], 'source': {'sha256': hashlib.sha256(self.pdf.read_bytes()).hexdigest()},
            'script_sha256': hashlib.sha256(b'{}').hexdigest(), 'rounds': [{'claims': claims}],
        }))
        topics = [{'title': 'Kostenanstieg', 'source': 1}, {'title': 'Ausnahmen', 'source': 2}]
        with patch('voting_nli.dialogue.coverage.Model') as model:
            respond = model.return_value.get_response
            respond.side_effect = [(json.dumps(data), {}) for data in [
                {'topics': [dict(topics[0], source=999)]}, {'topics': topics},
                {'matches': {'topic1': 'c1', 'topic2': 'c2, c999'}},
                {'matches': {'topic2': 'c2, c999'}},
                {'matches': {'topic1': None}},
            ]]
            status, report = self.request('POST', endpoint, {})
            self.assertEqual(status, 200)
            self.assertEqual(report['topics'][0]['match'], {'turn_id': 't1', 'text': 'Kosten steigen.'})
            self.assertEqual(report['topics'][0]['quote'], 'Die Kosten steigen.')
            self.assertEqual(report['topics'][1]['page'], 4)
            self.assertNotIn('Unrelated proposal.', respond.call_args_list[0].args[0])
            self.assertIsNone(report['topics'][1]['match'])
            self.assertTrue(report['topics'][1]['unchecked'])
            self.assertNotIn('Unverified sentence.', respond.call_args_list[2].args[0])
            status, report = self.request('POST', endpoint, {})
            self.assertEqual(status, 200)
            self.assertEqual(report['topics'][0]['match']['turn_id'], 't1')
            self.assertIsNone(report['topics'][1]['match'])
            self.assertNotIn('unchecked', report['topics'][1])
            self.assertEqual(self.request('POST', endpoint, {}), (200, report))
            self.assertEqual(respond.call_count, 5)
            self.assertEqual(Jobs(self.root).snapshot(directory.name)['coverage'], report)

    def test_podcast_outputs_progress_downloads_and_incomplete_review_resume(self):
        calls = []

        def generate(pdf, vote, directory, resume=False, *, language):
            calls.append((pdf.name, vote, language, resume))
            directory.mkdir(exist_ok=True)
            (directory / 'draft.json').write_text('{}')
            (directory / 'podcast.wav').write_bytes(b'RIFF example audio')
            (directory / 'review.html').write_text('<h1>Review</h1>')
            (directory / 'final-script.md').write_text('Transcript')
            state = {'vote': vote, 'language': language, 'source': {'path': str(pdf)},
                     'stage': 'complete', 'audio': {'duration_seconds': 481.2},
                     'result': {'review_status': 'complete' if resume else 'partial'}}
            (directory / 'pipeline.json').write_text(json.dumps(state))

        with patch('voting_nli.web.create_podcast', side_effect=generate):
            ballot_date = '2026-11-29'
            vote = next(iter(BALLOTS[ballot_date]['it']['proposals']))
            status, error = self.request('POST', '/api/podcasts', {'vote': vote, 'language': 'fr'})
            self.assertEqual(status, 400)
            self.assertIn('Sprache und Vorlage', error['error'])
            status, job = self.request('POST', '/api/podcasts', {'vote': vote, 'language': 'it', 'ballot_date': ballot_date})
            self.assertEqual(status, 202)
            done = self.wait(job['id'])
            self.assertEqual(done['duration_seconds'], 481.2)
            self.assertEqual(done['review_status'], 'partial')
            self.assertTrue(done['can_resume'])
            self.assertEqual(Jobs(self.root).snapshot(job['id'])['language'], 'it')
            self.assertEqual(Jobs(self.root).snapshot(job['id'])['ballot_date'], ballot_date)
            self.assertEqual(self.request('GET', done['artifacts']['podcast.wav']), (200, b'RIFF example audio'))
            self.assertEqual(self.request('HEAD', done['artifacts']['podcast.wav']), (200, b''))
            self.assertEqual(self.request('GET', done['artifacts']['podcast.wav'], headers={'Range': 'bytes=0-3'}), (206, b'RIFF'))
            self.assertEqual(self.request('GET', done['artifacts']['podcast.wav'], headers={'Range': 'bytes=-5'}), (206, b'audio'))
            self.assertEqual(self.request('GET', done['artifacts']['podcast.wav'], headers={'Range': 'bytes=999-'}), (416, b''))
            self.assertEqual(self.request('GET', done['artifacts']['review.html'])[0], 200)
            self.assertEqual(self.request('GET', done['artifacts']['final-script.md']), (200, b'Transcript'))
            self.assertNotIn(str(self.root), json.dumps(done))
            for name in ('pipeline.json', 'draft.json', '..%2Fpipeline.json', '../pipeline.json'):
                self.assertEqual(self.request('GET', f"/api/jobs/{job['id']}/{name}")[0], 404)
            status, resumed = self.request('POST', f"/api/jobs/{job['id']}/resume", {})
            self.assertEqual(status, 202)
            self.assertFalse(self.wait(resumed['id'])['can_resume'])
            self.assertEqual(calls, [('2026_11_29_it.pdf', vote, 'it', False),
                                     ('2026_11_29_it.pdf', vote, 'it', True)])

    def test_failed_podcast_verification_offers_resume_without_configuration_warning(self):
        job_id = 'd' * 32
        directory = self.root / job_id
        directory.mkdir()
        (directory / 'pipeline.json').write_text(json.dumps({
            'vote': PROPOSALS[0], 'stage': 'verification', 'status': 'failed',
            'pipeline_version': 4, 'error_type': 'ValueError',
        }))
        jobs = Jobs(self.root)
        with patch('voting_nli.web.create_podcast', side_effect=ValueError('secret-token')):
            jobs._run(job_id, True)
        for job in (jobs.snapshot(job_id), Jobs(self.root).snapshot(job_id)):
            self.assertTrue(job['can_resume'])
            self.assertIn('Prüfung', job['error'])
            self.assertNotIn('Serverkonfiguration', job['error'])
            self.assertNotIn('secret-token', job['error'])

    def test_unresolved_strict_podcast_stops_before_speech(self):
        job_id = 'e' * 32
        directory = self.root / job_id
        directory.mkdir()
        (directory / 'pipeline.json').write_text(json.dumps({
            'vote': PROPOSALS[0], 'stage': 'verification', 'status': 'failed',
            'pipeline_version': 4, 'needs_review': True,
        }))
        saved = Jobs(self.root).snapshot(job_id)
        self.assertTrue(saved['strict'])
        self.assertIn('kein Audio', saved['error'])
        self.assertFalse(saved['can_resume'])
        self.assertEqual(saved['artifacts'], {})

    def test_browser_refresh_and_server_restart_recover_saved_podcasts(self):
        job_id = 'a' * 32
        directory = self.root / job_id
        directory.mkdir()
        (directory / 'draft.json').write_text('{}')
        (directory / 'pipeline.json').write_text(json.dumps({'vote': PROPOSALS[0], 'stage': 'audio'}))
        recovered = Jobs(self.root).snapshot(job_id)
        self.assertEqual(recovered['status'], 'interrupted')
        self.assertTrue(recovered['can_resume'])
        self.assertEqual(recovered['stage'], 'audio')
        self.jobs.jobs[job_id] = {'id': job_id, 'kind': 'podcast', 'vote': PROPOSALS[0], 'status': 'failed'}
        self.assertEqual(self.request('GET', '/api/jobs')[1]['jobs'][0]['id'], job_id)

    def test_failed_claim_does_not_expose_upstream_secrets_or_fake_a_result(self):
        with patch('voting_nli.web.check_booklet', side_effect=RuntimeError('secret-token')):
            _, job = self.request('POST', '/api/check', {'claim': 'A claim', 'vote': PROPOSALS[0]})
            failed = self.wait(job['id'])
            self.assertEqual(failed['status'], 'failed')
            self.assertNotIn('secret-token', json.dumps(failed))
            self.assertNotIn('result', failed)

    def test_failed_dialogue_reports_format_error_after_server_restart(self):
        job_id = 'b' * 32
        directory = self.root / job_id
        directory.mkdir()
        (directory / 'pipeline.json').write_text(json.dumps({
            'vote': PROPOSALS[0], 'stage': 'dialogue', 'status': 'failed', 'error_type': 'ValueError',
            'model_calls': [{'validation_error': 'Upstream detail secret-token'}],
        }))
        recovered = Jobs(self.root).snapshot(job_id)
        self.assertEqual(recovered['status'], 'failed')
        self.assertIn('Dialogformat', recovered['error'])
        self.assertNotIn('Serverkonfiguration', recovered['error'])
        self.assertNotIn('secret-token', recovered['error'])
        self.assertTrue(recovered['can_resume'])

    def test_configuration_error_does_not_expose_values(self):
        error = ValidationError.from_exception_data('Settings', [{'type': 'missing', 'loc': ('api_key',), 'input': {'secret': 'secret-token'}}])
        with patch('voting_nli.web.Settings', side_effect=error):
            status, data = self.request('POST', '/api/check', {'claim': 'A claim', 'vote': PROPOSALS[0]})
        self.assertEqual(status, 503)
        self.assertIn('API_KEY', data['error'])
        self.assertNotIn('secret-token', json.dumps(data))
        self.assertEqual(self.jobs.all(), [])

    def test_rejects_invalid_inputs_unknown_routes_and_remote_origins_before_model_calls(self):
        with patch('voting_nli.web.check_booklet') as check:
            for body in ([], {}, {'vote': PROPOSALS[0], 'claim': ' '}, {'vote': PROPOSALS[0], 'claim': 'x' * 1201}, {'vote': '../../.env', 'claim': 'text'}):
                self.assertEqual(self.request('POST', '/api/check', body)[0], 400)
            self.assertEqual(self.request('POST', '/api/check', {
                'vote': PROPOSALS[0], 'claim': 'A claim', 'evidence_rag': 'true',
            })[0], 400)
            for mode in ('unknown', 'retrieval-first'):
                self.assertEqual(self.request('POST', '/api/check', {
                    'vote': PROPOSALS[0], 'claim': 'A claim', 'booklet_mode': mode, 'evidence_rag': True,
                })[0], 400)
            self.assertEqual(self.request('POST', '/api/check', raw=b'{')[0], 400)
            self.assertEqual(self.request('POST', '/api/check', {}, headers={'Content-Type': 'text/plain'})[0], 415)
            self.assertEqual(self.request('POST', '/api/check', {}, headers={'Content-Type': 'application/json', 'Origin': 'https://untrusted.example'})[0], 403)
            self.assertEqual(self.request('GET', '/api/jobs', headers={'Host': 'untrusted.example'})[0], 403)
            self.assertEqual(self.request('POST', '/api/unknown', {})[0], 404)
            self.assertEqual(self.request('GET', '/api/jobs/' + 'f' * 32)[0], 404)
            self.assertEqual(self.request('GET', '/api/unknown')[0], 404)
            check.assert_not_called()

    def test_running_job_blocks_duplicate_requests(self):
        release = threading.Event()
        started = threading.Event()

        def check(*args, **kwargs):
            started.set()
            release.wait(3)
            return {'label': 1, 'evidence': []}

        with patch('voting_nli.web.check_booklet', side_effect=check):
            try:
                _, job = self.request('POST', '/api/check', {'claim': 'A claim', 'vote': PROPOSALS[0]})
                self.assertTrue(started.wait(1))
                status, _ = self.request('POST', '/api/check', {'claim': 'Another claim', 'vote': PROPOSALS[1]})
                self.assertEqual(status, 409)
            finally:
                release.set()
                self.wait(job['id'])

    def test_completed_claim_survives_restart_and_download_preserves_evidence(self):
        result = {'label': 0, 'evidence': [{'page': 3, 'text': 'Original quotation'}], 'metrics': {}}
        with patch('voting_nli.web.check_booklet', return_value=result):
            _, job = self.request('POST', '/api/check', {'claim': '  A claim  ', 'vote': PROPOSALS[0]})
            done = self.wait(job['id'])
        restored = Jobs(self.root).snapshot(job['id'])
        self.assertEqual(restored['result'], result)
        self.assertEqual(restored['claim'], 'A claim')
        self.assertEqual(restored['created_at'], done['created_at'])
        status, downloaded = self.request('GET', restored['artifacts']['check.json'])
        self.assertEqual(status, 200)
        self.assertEqual(downloaded['result'], result)
        self.assertNotIn(str(self.root), json.dumps(downloaded))

    def test_interrupted_claim_can_be_reopened_and_corrupt_history_does_not_block_startup(self):
        for job_id, content in [('c' * 32, '{'), ('d' * 32, json.dumps({
            'id': 'd' * 32, 'kind': 'check', 'vote': PROPOSALS[0], 'claim': 'Saved claim', 'status': 'running',
        }))]:
            directory = self.root / job_id
            directory.mkdir()
            (directory / 'check.json').write_text(content)
        with self.assertLogs(level='WARNING'):
            recovered = Jobs(self.root).all()
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]['claim'], 'Saved claim')
        self.assertEqual(recovered[0]['status'], 'interrupted')
        self.assertFalse(recovered[0]['can_resume'])

    def test_readiness_reports_missing_configuration_without_exposing_values(self):
        error = ValidationError.from_exception_data('SpeechSettings', [
            {'type': 'missing', 'loc': ('api_key',), 'input': {'secret': 'secret-token'}},
        ])
        settings = SimpleNamespace(api_key='secret-token', base_url='https://private.example', model='model')
        with patch('voting_nli.web.Settings', return_value=settings), \
                patch('voting_nli.web.SpeechSettings', side_effect=error):
            status, response = self.request('GET', '/api/jobs')
        self.assertEqual(status, 200)
        self.assertTrue(response['configuration']['check_ready'])
        self.assertFalse(response['configuration']['podcast_ready'])
        self.assertIn('LLMHUB_API_KEY', response['configuration']['issues'][0])
        self.assertNotIn('secret-token', json.dumps(response))
        self.assertNotIn('private.example', json.dumps(response))
        with patch('voting_nli.web.PDF', self.root / 'missing.pdf'):
            configuration = self.request('GET', '/api/jobs')[1]['configuration']
        self.assertFalse(configuration['check_ready'])
        self.assertFalse(configuration['podcast_ready'])

    def test_readiness_exposes_optional_retrieval_support_without_loading_model(self):
        with patch('voting_nli.web.find_spec', return_value=None), patch('voting_nli.web.LocalEvidenceRetriever') as retriever:
            configuration = self.request('GET', '/api/jobs')[1]['configuration']
            self.assertTrue(configuration['check_ready'])
            self.assertFalse(configuration['evidence_rag_available'])
            retriever.assert_not_called()
        with patch('voting_nli.web.find_spec', return_value=object()):
            configuration = self.request('GET', '/api/jobs')[1]['configuration']
            self.assertTrue(configuration['evidence_rag_available'])

    def test_storage_failure_returns_actionable_error_without_starting_inference(self):
        with patch('voting_nli.web.write_json', side_effect=OSError('secret path')), \
                patch('voting_nli.web.check_booklet') as check:
            status, response = self.request('POST', '/api/check', {'claim': 'A claim', 'vote': PROPOSALS[0]})
        self.assertEqual(status, 500)
        self.assertIn('Schreibrechte', response['error'])
        self.assertNotIn('secret path', response['error'])
        self.assertEqual(self.jobs.all(), [])
        check.assert_not_called()

    def test_saved_claim_highlights_are_cached_and_downloadable_as_a_real_pdf(self):
        job_id = 'e' * 32
        directory = self.root / job_id
        directory.mkdir()
        saved = {'id': job_id, 'kind': 'check', 'vote': PROPOSALS[0], 'claim': 'A claim',
                 'status': 'complete', 'result': {'label': 2, 'evidence': [{'page': 1, 'text': 'Die Kosten steigen.'}]}}
        (directory / 'check.json').write_text(json.dumps(saved))
        self.jobs.jobs[job_id] = saved.copy()
        original = self.pdf.read_bytes()
        with patch('voting_nli.web.check_booklet') as check:
            status, data = self.request('GET', f'/api/jobs/{job_id}/highlights')
            self.assertEqual(status, 200)
            self.assertTrue(data['evidence'][0]['rects'])
            self.assertEqual(data['pdf_url'], f'/api/jobs/{job_id}/evidence.pdf')
            self.assertEqual(self.jobs.snapshot(job_id)['result'], saved['result'])
            with patch('voting_nli.web.highlight_evidence', side_effect=AssertionError('must reuse cache')):
                self.assertEqual(Jobs(self.root).highlights(job_id), data)
                status, annotated = self.request('GET', data['pdf_url'])
                self.assertEqual(status, 200)
                self.assertTrue(annotated.startswith(b'%PDF'))
                self.assertEqual(self.request('HEAD', data['pdf_url']), (200, b''))
                self.assertEqual(self.request('GET', data['pdf_url'], headers={'Range': 'bytes=0-3'}), (206, b'%PDF'))
            check.assert_not_called()
        self.assertEqual(self.pdf.read_bytes(), original)
        self.assertNotIn(str(self.root), json.dumps(data))

    def test_highlight_routes_reject_unfinished_jobs_and_leave_failed_highlighting_retryable(self):
        job_id = 'f' * 32
        (self.root / job_id).mkdir()
        job = {'id': job_id, 'kind': 'check', 'vote': PROPOSALS[0], 'status': 'running',
               'result': {'label': 1, 'evidence': []}}
        self.jobs.jobs[job_id] = job
        self.assertEqual(self.request('GET', f'/api/jobs/{job_id}/highlights')[0], 409)
        job['status'] = 'complete'
        with patch('voting_nli.web.highlight_evidence', side_effect=OSError('secret path')):
            status, response = self.request('GET', f'/api/jobs/{job_id}/highlights')
        self.assertEqual(status, 503)
        self.assertNotIn('secret path', response['error'])
        self.assertEqual(self.jobs.snapshot(job_id)['status'], 'complete')
        status, data = self.request('GET', f'/api/jobs/{job_id}/highlights')
        self.assertEqual(status, 200)
        self.assertEqual(data, {'evidence': [], 'pdf_url': None})
        self.assertEqual(self.request('GET', f'/api/jobs/{job_id}/evidence.pdf')[0], 404)
