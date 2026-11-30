# 调度消融工具对 DAG、槽位和完成证明的审计检查。
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import schedule_ablation as scheduling
from compare_prefetch import audit_residency, digest
import test_prefetch_tools as fixtures
from test_prefetch_tools import residency, write


def trace(mode):
    serial = mode == "naive"
    names = ["q_gpu_ready", "q_d2h_ready", "selection_ready" if serial else "selection", "kv_projection_to_host",
             "kv_d2h_ready", "miss_read_and_reconcile", "history_h2d", "append_and_selection" if serial else "append_current_kv",
             "current_h2d", "attention_until_boundary", "buffered_ssd_store", "next_layer_prefetch"]
    deps = [[], [0], [7, 1] if serial else [1], [] if serial else [2], [3], [2], [5] if serial else [2],
            [4] if serial else [4, 2], [7], [8, 6] if serial else [8], [7] if serial else [9, 7], [9] if serial else []]
    rows = [dict(event="define", frame=1, task=i, layer=0, position=3, mode=mode, name=name, resource="host",
                 predecessors=deps[i], estimate_ns=1, origin_ns=0, clock="steady_clock_ns") for i, name in enumerate(names)]
    # Use a topological serial trace for deterministic audit arithmetic.
    order = [0, 1, 3, 4, 7, 2, 5, 6, 8, 9, 10, 11] if serial else list(range(12))
    for time, task in enumerate(order):
        rows.append(dict(event="start", frame=1, task=task, timestamp_ns=2*time, fence=""))
        proof = ("query_dependency_reuse" if mode == "overlap+sync_reuse" else "attention_backend_complete") if task == 9 else ""
        rows.append(dict(event="complete", frame=1, task=task, timestamp_ns=2*time+1, fence=proof))
    return rows


def jsonlines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def block_trace(mode):
    if mode == "naive": return []
    specs = [("block_read_h0_b1_v2", "ssd", []), ("block_h2d_h0_b1_v2", "h2d", [0]),
             ("historical_blocks_ready", "host", [1])]
    rows = [dict(event="define", frame=1, task=i, layer=0, position=3, mode=mode, name=name,
                 resource=resource, predecessors=deps, estimate_ns=1, origin_ns=0, clock="steady_clock_ns")
            for i, (name, resource, deps) in enumerate(specs)]
    for i, proof in enumerate(("original_read_complete", "copy_ticket_complete", "all_block_copies_complete")):
        rows.extend([dict(event="start", frame=1, task=i, timestamp_ns=2*i, fence=""),
                     dict(event="complete", frame=1, task=i, timestamp_ns=2*i+1, fence=proof)])
    return rows


class ScheduleToolsTests(unittest.TestCase):
    def fixture(self, root):
        helper = fixtures.PrefetchToolsTests()
        source, candidate = helper.fixture(root)
        manifest_path = scheduling.create(source / "result.json", root / "configs", root / "runs")
        manifest = json.loads(manifest_path.read_text())
        for variant in manifest["variants"]:
            folder = Path(variant["result"]).parent
            folder.mkdir(parents=True)
            for name in ("logits.f32", "selection.jsonl", "prefetch.jsonl", "residency.jsonl", "prompt.txt"):
                (folder / name).write_bytes((candidate / name).read_bytes())
            (folder / "selection.replay.jsonl").write_bytes((source / "selection.jsonl").read_bytes())
            config = json.loads(Path(variant["config"]).read_text())
            config["prompt"] = str(folder / "prompt.txt")
            config["attention"]["selection_replay"] = str(folder / "selection.replay.jsonl")
            write(folder / "config.json", config)
            value = json.loads((candidate / "result.json").read_text())
            value["attention"].update(schedule=variant["mode"], selection_source="replay")
            value["selection_replay_sha256"] = manifest["selection_sha256"]
            jsonlines(folder / "schedule.jsonl", trace(variant["mode"]))
            audit = scheduling.audit_schedule(folder / "schedule.jsonl", variant["mode"])
            jsonlines(folder/"schedule.blocks.jsonl",block_trace(variant["mode"]))
            audit.update(scheduling.audit_block_schedule(folder/"schedule.blocks.jsonl",variant["mode"]))
            metrics = {({"critical_path_ns": "observed_critical_path_sum_ms", "miss_projection_overlap_ns": "miss_projection_overlap_sum_ms",
                         "block_critical_path_ns": "block_observed_critical_path_sum_ms","device_attention_ns":"device_attention_event_ms"}.get(key, key)):
                       value / 1e6 if key.endswith("_ns") else value for key, value in audit.items()}
            value["schedule"] = dict(metrics, mode=variant["mode"], trace_enabled=True)
            value["schedule_trace_sha256"] = digest(folder / "schedule.jsonl")
            value["block_schedule_trace_sha256"] = digest(folder/"schedule.blocks.jsonl")
            write(folder / "result.json", value)
            helper.manifest(folder)
            run = json.loads((folder / "manifest.json").read_text())
            run["source_config_sha256"] = variant["config_sha256"]
            write(folder / "manifest.json", run)
        return manifest_path, manifest

    def test_preparation_and_full_report_preserve_fixed_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, manifest = self.fixture(Path(temporary))
            for variant in manifest["variants"]:
                config = json.loads(Path(variant["config"]).read_text())
                self.assertEqual(config["replay_token_ids"], [8])
                self.assertEqual(config["attention"]["schedule"], variant["mode"])
                self.assertTrue(config["attention"]["schedule_trace"])
            self.assertTrue(scheduling.report(path)["passed"])
            reference = Path(manifest["reference"])
            result = json.loads(reference.read_text())
            result["decode_input_token_ids"] = []
            write(reference, result)
            with self.assertRaisesRegex(ValueError, "one decode step"):
                scheduling.create(reference, Path(temporary) / "empty-configs", Path(temporary) / "empty-runs")
            self.assertFalse((Path(temporary) / "empty-configs").exists())

    def test_report_rejects_metric_and_provenance_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, manifest = self.fixture(Path(temporary))
            folder = Path(manifest["variants"][0]["result"]).parent
            result = json.loads((folder / "result.json").read_text())
            result["schedule"]["tasks"] += 1
            write(folder / "result.json", result)
            # Preserve valid result hashing while changing the recorded metric.
            run = json.loads((folder / "manifest.json").read_text())
            run["result_sha256"] = digest(folder / "result.json")
            write(folder / "manifest.json", run)
            with self.assertRaisesRegex(ValueError, "metric differs"): scheduling.report(path)
            manifest["variants"].pop()
            write(path, manifest)
            with self.assertRaisesRegex(ValueError, "three independent"): scheduling.report(path)

    def test_trace_rejects_dependency_violation_failed_and_incomplete_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "schedule.jsonl"
            good = trace("overlap")
            self.assertEqual(len(good), 36)
            wrong = copy.deepcopy(good)
            wrong[14]["task"] = 9  # attention starts before current H2D.
            for rows in (wrong, good[:-1], good + [dict(event="failed", frame=1, task=0, timestamp_ns=99)]):
                jsonlines(path, rows)
                with self.assertRaises(ValueError): scheduling.audit_schedule(path, "overlap")
            jsonlines(path, good)
            self.assertEqual(scheduling.audit_schedule(path, "overlap")["tasks"], 12)

    def test_streamed_h2d_can_start_before_the_read_batch_finishes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "schedule.jsonl"
            rows = trace("overlap")
            for row in rows:
                if row["event"] == "start" and row["task"] == 6:
                    row["timestamp_ns"] = 10
            jsonlines(path, rows)
            self.assertEqual(scheduling.audit_schedule(path, "overlap")["frames"], 1)
            wrong = copy.deepcopy(rows)
            wrong[7]["predecessors"] = [4, 6]
            jsonlines(path, wrong)
            with self.assertRaises(ValueError): scheduling.audit_schedule(path, "overlap")

    def test_next_layer_ssd_prefetch_can_overlap_current_attention(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "schedule.jsonl"
            for mode in ("overlap", "overlap+sync_reuse"):
                rows = trace(mode)
                for row in rows[12:]:
                    if row["task"] == 9 and row["event"] == "complete": row["timestamp_ns"] = 25
                    if row["task"] == 10: row["timestamp_ns"] += 6
                    if row["task"] == 11: row["timestamp_ns"] -= 3
                rows = rows[:12] + sorted(rows[12:], key=lambda row: row["timestamp_ns"])
                jsonlines(path, rows)
                self.assertEqual(scheduling.audit_schedule(path, mode)["frames"], 1)
                # 误加 attention 完成依赖时，这份提前执行记录必须被拒绝。
                wrong = copy.deepcopy(rows)
                wrong[11]["predecessors"] = [9]
                jsonlines(path, wrong)
                with self.assertRaisesRegex(ValueError, "before dependency completion"):
                    scheduling.audit_schedule(path, mode)

    def test_block_audit_requires_read_copy_and_complete_join(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"schedule.blocks.jsonl"
            good = block_trace("overlap")
            jsonlines(path,good)
            self.assertEqual(scheduling.audit_block_schedule(path,"overlap"),
                             dict(block_frames=1,block_tasks=3,block_critical_path_ns=3))
            mutations=[]
            wrong=copy.deepcopy(good); wrong[1]["predecessors"]=[]; mutations.append(wrong)
            wrong=copy.deepcopy(good); wrong[2]["predecessors"]=[]; mutations.append(wrong)
            wrong=copy.deepcopy(good); wrong[4]["fence"]="cancel_ack"; mutations.append(wrong)
            wrong=copy.deepcopy(good); wrong[6]["fence"]="copy_submitted"; mutations.append(wrong)
            wrong=copy.deepcopy(good); wrong[1]["name"]="block_h2d_h0_b2_v2"; mutations.append(wrong)
            wrong=copy.deepcopy(good); wrong[0]["resource"]="gpu"; mutations.append(wrong)
            mutations.append(good[:-1])
            for rows in mutations:
                jsonlines(path,rows)
                with self.assertRaises(ValueError): scheduling.audit_block_schedule(path,"overlap")
            parent=Path(temporary)/"schedule.jsonl"
            jsonlines(parent,trace("overlap"))
            jsonlines(path,good)
            self.assertEqual(scheduling.audit_block_schedule(path,"overlap",parent)["block_frames"],1)
            changed=copy.deepcopy(good)
            for row in changed:
                if row["event"]=="define": row["position"]+=1
            for rows in ([],changed):
                jsonlines(path,rows)
                with self.assertRaisesRegex(ValueError,"block frames differ"):
                    scheduling.audit_block_schedule(path,"overlap",parent)

    def test_device_timing_requires_its_completion_proof(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"schedule.jsonl"
            good=trace("overlap+sync_reuse")
            completion=next(row for row in good if row["event"]=="complete" and row["task"]==9)
            completion.update(fence="attention_device_event",device_ns=1234)
            jsonlines(path,good)
            audit=scheduling.audit_schedule(path,"overlap+sync_reuse")
            self.assertEqual(audit["attention_device_receipts"],1)
            self.assertEqual(audit["selection_receipts"],1)
            self.assertEqual(audit["history_ready_receipts"],1)
            self.assertEqual(audit["attention_receipts"],1)
            self.assertEqual(audit["device_attention_ns"],1234)
            for patch in ({"device_ns":-1},{"fence":"query_dependency_reuse"}):
                wrong=copy.deepcopy(good)
                next(row for row in wrong if row["event"]=="complete" and row["task"]==9).update(patch)
                jsonlines(path,wrong)
                with self.assertRaises(ValueError): scheduling.audit_schedule(path,"overlap+sync_reuse")
            completion.pop("device_ns")
            jsonlines(path,good)
            with self.assertRaises(ValueError): scheduling.audit_schedule(path,"overlap+sync_reuse")

    def test_attention_receipt_proof_is_counted_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"schedule.jsonl"
            rows=trace("overlap+sync_reuse")
            next(row for row in rows if row["event"]=="complete" and row["task"]==9)['fence']='attention_dependency_reuse'
            jsonlines(path,rows)
            audit=scheduling.audit_schedule(path,"overlap+sync_reuse")
            self.assertEqual(audit['attention_boundary_receipts'],1)
            self.assertEqual(audit['attention_process_receipts'],0)
            self.assertEqual(audit['attention_backend_receipts'],0)
            self.assertEqual(audit['attention_receipts'],1)

    def test_projection_archive_keeps_independent_completion_in_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"schedule.jsonl"
            rows=trace("overlap")
            for row in rows:
                if row['event']=='define':
                    if row['task']==7: row['predecessors']=[4]
                    if row['task']==8: row['predecessors']=[3,5,6]
                    if row['task']==11: row['predecessors']=[7]
                elif row['event']=='complete':
                    if row['task']==3: row['fence']='kv_device_ready'
                    if row['task']==4: row.update(fence=scheduling.PROJECTION_ARCHIVE_PROOF,device_ns=2)
                    if row['task']==9: row.update(fence='attention_device_event',device_ns=3)
            jsonlines(path,rows)
            audit=scheduling.audit_schedule(path,'overlap')
            self.assertEqual(audit['attention_device_receipts'],1)
            self.assertEqual(audit['device_attention_ns'],3)
            wrong=copy.deepcopy(rows)
            next(r for r in wrong if r['event']=='complete' and r['task']==4)['fence']=scheduling.SHARED_ARCHIVE_PROOF
            jsonlines(path,wrong)
            with self.assertRaisesRegex(ValueError,'shared archive proof outside'):
                scheduling.audit_schedule(path,'overlap')
            wrong=copy.deepcopy(rows)
            next(r for r in wrong if r['event']=='define' and r['task']==4)['predecessors']=[8]
            jsonlines(path,wrong)
            with self.assertRaisesRegex(ValueError,'before dependency'):
                scheduling.audit_schedule(path,'overlap')

    def test_shared_writeback_depends_on_attention_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'schedule.jsonl'
            rows=trace('overlap+sync_reuse')[:12]
            for row in rows:
                if row['task']==7: row['predecessors']=[4]
                if row['task']==8: row['predecessors']=[3,5]
                if row['task']==9: row['predecessors']=[8,6]
                if row['task']==10: row['predecessors']=[9,7]
                if row['task']==11: row['predecessors']=[7]
            stamp=0
            for task,event in [(0,'start'),(0,'complete'),(1,'start'),(1,'complete'),(2,'start'),(2,'complete'),
                               (3,'start'),(3,'complete'),(4,'start'),(5,'start'),(5,'complete'),(6,'start'),
                               (6,'complete'),(8,'start'),(8,'complete'),(9,'start'),(9,'complete'),(4,'complete'),
                               (7,'start'),(7,'complete'),(10,'start'),(10,'complete'),(11,'start'),(11,'complete')]:
                row=dict(event=event,frame=1,task=task,timestamp_ns=stamp,fence='');stamp+=1
                if event=='complete':
                    if task==3: row['fence']='kv_device_ready'
                    if task==4: row.update(fence=scheduling.SHARED_ARCHIVE_PROOF,device_ns=1)
                    if task in (6,8): row['fence']='attention_upload_dependency'
                    if task==9: row.update(fence='attention_device_event',device_ns=1)
                rows.append(row)
            jsonlines(path,rows)
            self.assertEqual(scheduling.audit_schedule(path,'overlap+sync_reuse')['attention_device_receipts'],1)
            next(r for r in rows if r['event']=='define' and r['task']==10)['predecessors']=[7]
            jsonlines(path,rows)
            with self.assertRaisesRegex(ValueError,'dependencies differ'):
                scheduling.audit_schedule(path,'overlap+sync_reuse')

    def test_deferred_pin_keeps_copy_and_attention_lifetimes_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "residency.jsonl"
            rows = residency()
            waiting = dict(rows[2], event="attention_pin_waiting")
            jsonlines(path, [rows[0], waiting, rows[1], rows[3]])
            self.assertEqual(audit_residency(path, 2, 2)["attention_pins"], 1)
            for bad in ([rows[0], waiting, rows[3], rows[1]], [rows[0], waiting],
                        [rows[0], waiting, rows[1], dict(rows[3], epoch=2)]):
                jsonlines(path, bad)
                with self.assertRaises(ValueError): audit_residency(path, 2, 2)


if __name__ == "__main__": unittest.main()
