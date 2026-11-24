"""Opt-in, durable initial-contract edits; no model calls or relaxed validation.

Rejected proposals are not accepted contracts. Patches name an exact repairable
draft and undergo the caller's original complete validation before any commit.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time

MODES = {"replace_only", "draft_patch_v1"}
REQUIRED_FIELDS = frozenset({"canvas", "reading_order", "regions", "components", "semantic_relations",
    "palette", "typography", "asset_queries", "protected_anchors", "layout_system",
    "visual_slots", "representation_summary"})
PATCH_ROOTS = REQUIRED_FIELDS | {"visual_asset_identities"}
OBJECT_FIELDS = {"canvas", "palette", "typography", "layout_system"}
_SECRET = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}|\bBearer\s+[A-Za-z0-9._~+/-]{8,}", re.I)
_SECRET_KEYS = {"api_key", "apikey", "authorization", "access_token", "refresh_token", "password", "private_key"}
_HASH = re.compile(r"^[0-9a-f]{64}$")
# Only fixed, locally authored messages may become model-visible diagnostics.
# Never echo an arbitrary exception, JSON value, or credential-bearing field.
_REQUEST_ERRORS = {
    "Patch requires 1-32 explicit operations": (
        "invalid_operation_count", "Send between 1 and 32 explicit patch operations."),
    "Invalid patch operation fields": (
        "invalid_operation_fields", "Each operation must be an object containing only op, path, and optionally value; remove extra fields."),
    "Only add/replace/remove operations are supported": (
        "invalid_operation_kind_or_value", "Use add, replace, or remove; add and replace require a value field."),
    "Patch requires a bounded absolute JSON Pointer": (
        "invalid_pointer", "Use an absolute JSON Pointer beginning with / and no longer than 240 characters."),
    "Invalid JSON Pointer escape or depth": (
        "invalid_pointer_escape_or_depth", "Escape ~ as ~0 and / as ~1 inside pointer tokens; use no more than 12 levels."),
    "Patch path is outside contract fields": (
        "invalid_pointer_root", "Target a declared top-level contract field and do not use empty pointer tokens."),
    "Array index must be a canonical nonnegative integer": (
        "invalid_array_index", "Use an existing array index without leading zeros; - is allowed only when appending with add."),
    "Array index is outside the draft": (
        "array_index_out_of_bounds", "Inspect the current draft array and target a valid index; add may append at its length."),
    "Patch ancestor does not exist": (
        "missing_pointer_ancestor", "Inspect the current draft and add missing parent containers before editing their children."),
    "Patch target does not exist": (
        "missing_patch_target", "Inspect the current draft; use add for a new object key and replace or remove for existing keys."),
    "Patch parent is not a container": (
        "invalid_patch_parent", "Target a child of an object or array; replace a scalar directly before adding children."),
}


def edit_mode(value=None):
    value = os.environ.get("SCIFIG_CONTRACT_EDIT_MODE", "replace_only") if value is None else value
    if not isinstance(value, str) or value not in MODES:
        raise ValueError("Unsupported contract edit mode")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _sensitive(value):
    if isinstance(value, dict):
        return any(str(key).lower() in _SECRET_KEYS or _sensitive(child) for key, child in value.items())
    if isinstance(value, list):
        return any(_sensitive(child) for child in value)
    return isinstance(value, str) and bool(_SECRET.search(value))


def _write(path, value, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError("Immutable contract draft record changed")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _sealed(value, key):
    return {**value, key: digest(value)}


def _verify(value, key):
    if value.get(key) != digest({k: v for k, v in value.items() if k != key}):
        raise ValueError("Contract draft audit record hash mismatch")
    return value


def _tokens(path):
    if not isinstance(path, str) or not path.startswith("/") or len(path) > 240:
        raise ValueError("Patch requires a bounded absolute JSON Pointer")
    parts = path[1:].split("/")
    if len(parts) > 12 or any(re.search(r"~(?![01])", part) for part in parts):
        raise ValueError("Invalid JSON Pointer escape or depth")
    parts = [part.replace("~1", "/").replace("~0", "~") for part in parts]
    if not parts or parts[0] not in PATCH_ROOTS or any(not part for part in parts):
        raise ValueError("Patch path is outside contract fields")
    return parts


def _index(token, length, *, add=False):
    if token == "-" and add:
        return length
    if not re.fullmatch(r"0|[1-9][0-9]*", token):
        raise ValueError("Array index must be a canonical nonnegative integer")
    value = int(token)
    if value < 0 or value >= length + int(add):
        raise ValueError("Array index is outside the draft")
    return value


def apply_operations(contract, operations):
    if not isinstance(operations, list) or not 1 <= len(operations) <= 32:
        raise ValueError("Patch requires 1-32 explicit operations")
    if len(canonical(operations).encode()) > 64000 or _sensitive(operations):
        raise ValueError("Patch exceeds size limit or contains credential material")
    updated = deepcopy(contract)
    for operation in operations:
        if not isinstance(operation, dict) or set(operation) - {"op", "path", "value"}:
            raise ValueError("Invalid patch operation fields")
        op = operation.get("op")
        if op not in {"add", "replace", "remove"} or (op != "remove" and "value" not in operation):
            raise ValueError("Only add/replace/remove operations are supported")
        parts = _tokens(operation.get("path"))
        parent = updated
        for token in parts[:-1]:
            if isinstance(parent, list):
                parent = parent[_index(token, len(parent))]
            elif isinstance(parent, dict) and token in parent:
                parent = parent[token]
            else:
                raise ValueError("Patch ancestor does not exist")
        token = parts[-1]
        if isinstance(parent, list):
            index = _index(token, len(parent), add=op == "add")
            if op == "add":
                parent.insert(index, deepcopy(operation["value"]))
            elif op == "replace":
                parent[index] = deepcopy(operation["value"])
            else:
                parent.pop(index)
        elif isinstance(parent, dict):
            if op != "add" and token not in parent:
                raise ValueError("Patch target does not exist")
            if op == "remove":
                del parent[token]
            else:
                parent[token] = deepcopy(operation["value"])
        else:
            raise ValueError("Patch parent is not a container")
    return updated


class ContractDraftStore:
    def __init__(self, run_dir, *, context_hash):
        if not isinstance(context_hash, str) or not _HASH.fullmatch(context_hash):
            raise ValueError("Contract drafts require an immutable context hash")
        self.root = Path(run_dir) / "contract_drafts"
        self.context_hash = context_hash

    @contextmanager
    def _locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "draft.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _head(self):
        path = self.root / "head.json"
        head = json.loads(path.read_text()) if path.is_file() else {}
        if head:
            _verify(head, "head_sha256")
        if head and head.get("context_hash") != self.context_hash:
            raise ValueError("Contract draft context changed")
        return head

    def _draft(self, sha):
        if not isinstance(sha, str) or not _HASH.fullmatch(sha):
            raise ValueError("Invalid draft hash")
        value = json.loads((self.root / "objects" / f"{sha}.json").read_text())
        if value.get("context_hash") != self.context_hash or digest(value["contract"]) != sha:
            raise ValueError("Contract draft hash/context mismatch")
        return value["contract"]

    def _publish_head(self, receipt):
        previous = self._head()
        progress_path = self.root / "inspection_progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
        carry_progress = (previous.get("status") == receipt["status"] == "rejected"
            and progress.get("draft_sha256") == previous.get("draft_sha256")
            and previous.get("draft_sha256") != receipt["head_after"]
            and self._error_context_signature(self._draft(previous["draft_sha256"]),
                previous.get("validation_errors", [])) == self._error_context_signature(
                    self._draft(receipt["head_after"]), receipt.get("validation_errors", [])))
        _write(self.root / "head.json", _sealed({"context_hash": self.context_hash,
            "draft_sha256": receipt["head_after"], "parent_hash": receipt["parent_hash"],
            "attempt_sha256": receipt["request_sha256"], "status": receipt["status"],
            "validation_errors": receipt.get("validation_errors", []),
            "repair_guidance": receipt.get("result", {}).get("repair_guidance")}, "head_sha256"))
        if carry_progress:
            # Changing an unrelated field is not a fresh opportunity to inspect
            # the same unchanged errors. A real error-context edit still resets.
            progress.update(draft_sha256=receipt["head_after"],
                            carried_from_draft_sha256=previous["draft_sha256"])
            _write(progress_path, progress)

    @staticmethod
    def _error_index(errors):
        """Index every diagnostic, independently of the short display preview."""
        index = {}
        for number, error in enumerate(errors):
            text = str(error)
            paths = [f"/{field}/{item}" for field, item in re.findall(
                r"\b(visual_slots|components|regions|visual_asset_identities)\[(\d+)\]", text)]
            for field in ("alignment_groups", "scale_groups", "connector_corridors",
                          "component_density_targets", "primary_axis", "reduction_policy"):
                if re.search(r"\b" + field + r"\b", text):
                    paths.append("/layout_system/" + field)
            if not paths:
                paths = ["/" + field for field in sorted(PATCH_ROOTS)
                         if re.search(r"\b" + field + r"\b", text)]
            # Unlocalized errors remain visible in the complete index rather
            # than silently disappearing from the summary.
            for path in dict.fromkeys(paths or [None]):
                index.setdefault(path, []).append(number)
        return [{"path": path, "error_indices": numbers} for path, numbers in index.items()]

    @staticmethod
    def _resolve(contract, pointer):
        value = contract
        for token in _tokens(pointer):
            value = value[_index(token, len(value))] if isinstance(value, list) else value[token]
        return value

    def _error_context_signature(self, contract, errors):
        paths = self._error_paths(contract, errors=errors)
        # If the validator does not localize an error, no contract edit can be
        # safely declared irrelevant to it.
        localized = paths and all(item["path"] is not None for item in self._error_index(errors))
        values = {path: self._resolve(contract, path) for path in paths} if localized else contract
        return digest({"errors": errors, "fields": values})

    def summary(self):
        head = self._head()
        if not head:
            return {"mode": "draft_patch_v1", "draft_sha256": None}
        contract = self._draft(head["draft_sha256"])
        errors = head.get("validation_errors", [])
        regions = [str(x.get("id", "")) for x in contract.get("regions", []) if isinstance(x, dict)]
        components = [str(x.get("id", "")) for x in contract.get("components", []) if isinstance(x, dict)]
        return {"mode": "draft_patch_v1", "draft_sha256": head["draft_sha256"],
                "status": head["status"], "validation_errors": [str(x)[:250] for x in errors[:12]],
                "validation_error_count": len(errors),
                "validation_errors_sha256": digest(errors),
                "validation_error_index": self._error_index(errors),
                "validation_error_preview_complete": len(errors) <= 12 and all(len(str(x)) <= 250 for x in errors),
                "validation_error_inspection": "Use inspect_contract_draft(error_offset=N) for full diagnostic pages; error indices are zero-based. The preview is not the complete repair scope.",
                "repair_guidance": head.get("repair_guidance"),
                "json_pointer_rules": {
                    "root_is_contract_object": True,
                    "wrapper_prefix_allowed": False,
                    "instruction": "Use /components/0 or /visual_asset_identities/0 directly, never /contract/components/0. Array indices are zero-based and must exist; - is allowed only for add at an array end.",
                    "editable_roots": sorted(PATCH_ROOTS),
                    "array_lengths": {key: len(contract[key]) for key in sorted(PATCH_ROOTS)
                                      if isinstance(contract.get(key), list)},
                },
                "field_counts": {key: len(contract[key]) if isinstance(contract.get(key), list) else None
                                 for key in ("regions", "components", "visual_slots")},
                "region_ids": [x[:64] for x in regions[:7]],
                "component_ids": [x[:48] for x in components[:42]],
                "summary_truncated": len(regions) > 7 or len(components) > 42 or any(len(x) > 64 for x in regions)
                    or any(len(x) > 48 for x in components) or len(head.get("validation_errors", [])) > 12
                    or any(len(str(x)) > 250 for x in head.get("validation_errors", [])),
                "full_registry_inspection_paths": ["/regions", "/components"],
                "inspection_hint": "Use specific /regions/N or /components/N paths if a full registry exceeds the inspection limit."}

    def inspection_stalled(self):
        head = self._head()
        path = self.root / "inspection_progress.json"
        progress = json.loads(path.read_text()) if path.is_file() else {}
        return (head.get("status") == "rejected"
                and progress.get("draft_sha256") == head.get("draft_sha256")
                and (progress.get("complete_reads", 0) >= 2 or progress.get("no_new_reads", 0) >= 2
                     or progress.get("all_error_fields_read", False)))

    def _repair_context(self, contract, summary):
        """Expose both sides of slot/component mismatches, not a guessed patch."""
        selected = {path: self._resolve(contract, path) for path in self._error_paths(contract)}
        complete = bool(selected) and len(canonical(selected)) <= 6000
        return {"complete": complete, "related_fields": selected if complete else {},
                "instruction": "Resolve each slot and its owning component consistently with the source. "
                "Use patch_contract with the exact draft_sha256; do not relax validation or change unrelated content."}

    @staticmethod
    def _visible_leaves(value, path):
        # Parent and child inspections of the same content count as the same evidence.
        if isinstance(value, dict) and value:
            return {leaf for key, child in value.items()
                    for leaf in ContractDraftStore._visible_leaves(child, path + "/" + str(key).replace("~", "~0").replace("/", "~1"))}
        if isinstance(value, list) and value:
            return {leaf for i, child in enumerate(value)
                    for leaf in ContractDraftStore._visible_leaves(child, path + f"/{i}")}
        return {path}

    def _error_paths(self, contract, *, errors=None):
        # Read the complete on-disk error list, not the 12-error display summary.
        errors = self._head().get("validation_errors", []) if errors is None else errors
        paths = []
        for item in self._error_index(errors):
            pointer = item["path"]
            if pointer is None:
                continue
            try:
                value = self._resolve(contract, pointer)
            except (ValueError, KeyError, TypeError, IndexError):
                # An absent child is itself invalid; expose its nearest existing
                # parent so the correction can be made without inventing state.
                parts = pointer.split("/")
                while len(parts) > 2:
                    parts.pop()
                    try:
                        parent = "/".join(parts)
                        self._resolve(contract, parent)
                    except (ValueError, KeyError, TypeError, IndexError):
                        continue
                    paths.append(parent)
                    break
                continue
            paths.append(pointer)
            if re.fullmatch(r"/visual_slots/\d+", pointer) and isinstance(value, dict):
                paths.extend(f"/components/{i}" for i, component in enumerate(contract.get("components", []))
                             if isinstance(component, dict) and component.get("id") == value.get("component_id"))
            if re.fullmatch(r"/visual_asset_identities/\d+", pointer) and isinstance(value, dict):
                members = set(value.get("member_slot_ids") or [])
                paths.extend(f"/visual_slots/{i}" for i, slot in enumerate(contract.get("visual_slots", []))
                             if isinstance(slot, dict) and (slot.get("id") in members
                                 or slot.get("asset_identity_ref") == value.get("id")))
        return list(dict.fromkeys(paths))

    def inspect(self, *, base_draft_sha256=None, paths=None, error_offset=None):
        with self._locked():
            summary = self.summary()
            sha = summary.get("draft_sha256")
            if not sha:
                return {"ok": False, "error": "No repairable initial contract draft exists"}
            if base_draft_sha256 and base_draft_sha256 != sha:
                return {"ok": False, "error": "stale_draft_base", **summary}
            errors = self._head().get("validation_errors", [])
            if error_offset is not None and (type(error_offset) is not int or not 0 <= error_offset <= len(errors)):
                return {"ok": False, "error": "error_offset must be an existing zero-based diagnostic index or the total count", **summary}
            contract = self._draft(sha)
            repair_context = self._repair_context(contract, summary)
            if self.inspection_stalled():
                return {"ok": False, "error": "contract_inspection_stalled", **summary,
                        "repair_context": repair_context, "next_action": "patch_contract",
                        "instruction": "Inspection of this unchanged rejected draft is exhausted: the relevant paged error context is complete, complete error context was repeated, or two reads returned no new error-related fields or diagnostics. Submit a source-grounded correction instead of inspecting it again."}
            progress_path = self.root / "inspection_progress.json"
            progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
            if progress.get("draft_sha256") != sha:
                progress = {"draft_sha256": sha}
            seen = set(progress.get("seen_leaves", []))
            seen_errors = set(progress.get("seen_error_indices", []))
            def resolve(pointer):
                return self._resolve(contract, pointer)
            error_paths = self._error_paths(contract)
            error_leaves = {leaf for pointer in error_paths
                            for leaf in self._visible_leaves(resolve(pointer), pointer)}
            def pending_pages():
                pending = []
                queue = list(error_paths)
                while queue:
                    pointer = queue.pop(0)
                    value = resolve(pointer)
                    if self._visible_leaves(value, pointer).issubset(seen):
                        continue
                    if len(canonical({pointer: value})) > 6000:
                        if isinstance(value, dict) and value:
                            queue[:0] = [pointer + "/" + str(key).replace("~", "~0").replace("/", "~1") for key in value]
                            continue
                        if isinstance(value, list) and value:
                            queue[:0] = [pointer + f"/{i}" for i in range(len(value))]
                            continue
                    pending.append(pointer)
                    if len(pending) == 12:
                        break
                return pending
            automatic_paths = paths is None
            if automatic_paths:
                paths = pending_pages()
            if not isinstance(paths, list) or len(paths) > 12:
                return {"ok": False, "error": "Inspect at most 12 explicit JSON Pointers"}
            values, truncated = {}, False
            for path in paths:
                value = contract
                try:
                    for token in _tokens(path):
                        value = value[_index(token, len(value))] if isinstance(value, list) else value[token]
                except (ValueError, KeyError, TypeError):
                    return {"ok": False, "error": "Draft inspection path is invalid", **summary}
                candidate = {**values, path: value}
                if len(canonical(candidate)) > 6000:
                    truncated = True
                    continue  # One oversized field must not starve smaller fields on the page.
                values = candidate
            returned = set()
            for pointer, value in {**values, **repair_context.get("related_fields", {})}.items():
                returned.update(self._visible_leaves(value, pointer))
            new_reads = returned - seen
            # Reading new *unrelated* fields must not reset the bounded stall
            # counter. Allow diagnostic pagination itself to make progress too.
            new_error_reads = new_reads & error_leaves if error_paths else new_reads
            offset = (next((i for i in range(len(errors)) if i not in seen_errors), 0)
                      if error_offset is None else error_offset)
            error_numbers = set(range(offset, min(offset + 12, len(errors))))
            new_errors = error_numbers - seen_errors
            seen_errors.update(error_numbers)
            seen.update(returned)
            diagnostic_progress = bool(new_errors) and (error_offset is not None or automatic_paths)
            progress.update(seen_leaves=sorted(seen), seen_error_indices=sorted(seen_errors),
                            no_new_reads=0 if new_error_reads or diagnostic_progress else progress.get("no_new_reads", 0) + 1,
                            complete_reads=progress.get("complete_reads", 0) + int(
                                repair_context["complete"] and len(seen_errors) == len(errors)))
            next_paths = pending_pages()
            # If all fields fit in repair_context, preserve the existing two-read
            # allowance. Large contexts must remain pageable until both their
            # fields and complete diagnostics have been exposed.
            progress["all_error_fields_read"] = (bool(error_paths) and not next_paths
                and not repair_context["complete"] and len(seen_errors) == len(errors))
            _write(progress_path, progress)
            stalled = self.inspection_stalled()
            unseen_error = next((i for i in range(len(errors)) if i not in seen_errors), None)
            # The selected page and automatically supplied owner context often
            # overlap. Do not spend the tool-output envelope on identical data.
            repair_context = {**repair_context, "related_fields": {
                pointer: value for pointer, value in repair_context["related_fields"].items()
                if pointer not in values}}
            return {"ok": True, **summary, "selected": values, "truncated": truncated,
                    "repair_context": repair_context, "new_field_count": len(new_reads),
                    "new_error_field_count": len(new_error_reads),
                    "validation_error_page": [{"index": i, "message": errors[i]} for i in sorted(error_numbers)],
                    "error_offset": offset, "next_error_offset": unseen_error,
                    "new_error_count": len(new_errors),
                    "next_paths": next_paths,
                    "next_action": "patch_contract" if stalled or (not next_paths and unseen_error is None) else "inspect_contract_draft",
                    "progress_hint": "Only new error-related fields or full diagnostics count as inspection progress. Use next_paths and next_error_offset; patch inspected errors without waiting for unrelated fields. A category-only change must still satisfy the complete field combination.",
                    "inspection_stalled": stalled}

    def submit(self, contract, validate_and_commit):
        return self._attempt("replace", contract=contract, base=None, operations=None, validate=validate_and_commit)

    def patch(self, *, base_draft_sha256, operations, validate_and_commit):
        return self._attempt("patch", contract=None, base=base_draft_sha256,
                             operations=operations, validate=validate_and_commit)

    def _attempt(self, kind, *, contract, base, operations, validate):
        with self._locked():
            head = self._head()
            current = head.get("draft_sha256")
            request = {"kind": kind, "base_draft_sha256": base, "contract": contract, "operations": operations}
            try:
                if _sensitive(request) or len(canonical(request).encode()) > 256000:
                    raise ValueError("Contract request exceeds size limit or contains credential material")
                request_sha = digest({"context_hash": self.context_hash, **request})
                receipt_path = self.root / "attempts" / f"{request_sha}.json"
                if receipt_path.is_file():
                    receipt = _verify(json.loads(receipt_path.read_text()), "receipt_sha256")
                    if receipt.get("request_sha256") != request_sha or receipt.get("context_hash") != self.context_hash:
                        raise ValueError("Contract attempt identity mismatch")
                    if receipt.get("terminal") is not True:
                        return {"ok": False, "error": "incomplete_contract_attempt_requires_reconciliation"}
                    if receipt.get("head_after") != current:
                        recoverable = (receipt.get("parent_hash") == current
                            and receipt.get("head_after") == receipt.get("candidate_draft_sha256"))
                        if recoverable and receipt.get("status") == "accepted":
                            committed = self.root.parent / "figure_contract.json"
                            recoverable = committed.is_file() and digest(json.loads(committed.read_text())) == receipt["head_after"]
                        if not recoverable:
                            return {"ok": False, "error": "stale_replayed_contract_attempt", **self.summary()}
                        self._draft(receipt["head_after"])
                        self._publish_head(receipt)  # Replay a durable terminal decision, not validation/tool work.
                    return {**receipt["result"], "idempotent_replay": True}
                if head.get("status") == "accepted":
                    return {"ok": False, "error": "initial_contract_already_accepted"}
                if kind == "patch":
                    if not current or base != current:
                        return {"ok": False, "error": "stale_draft_base", **self.summary()}
                    contract = apply_operations(self._draft(base), operations)
                if not isinstance(contract, dict) or _sensitive(contract):
                    raise ValueError("Contract must be a credential-free JSON object")
                # Reject NaN, oversized objects, and accidentally inherited credentials.
                if len(canonical(contract).encode()) > 256000:
                    raise ValueError("Contract exceeds size limit")
            except (ValueError, TypeError, RecursionError) as exc:
                code, detail = _REQUEST_ERRORS.get(str(exc), (
                    "invalid_request_structure", "Submit bounded, credential-free JSON with valid contract fields and finite values."))
                return {"ok": False, "error": "invalid_contract_draft_request", **self.summary(),
                        "request_error_code": code, "request_error_detail": detail,
                        "next_step": "Correct the request format and retry against the unchanged draft hash; semantic validation remains required."}
            candidate_sha = digest(contract)
            _write(self.root / "objects" / f"{candidate_sha}.json", {
                "schema": "scifig-contract-draft/v1", "context_hash": self.context_hash,
                "draft_sha256": candidate_sha, "contract": contract}, immutable=True)
            receipt = {"schema": "scifig-contract-edit-attempt/v1", "context_hash": self.context_hash,
                       "request_sha256": request_sha, "kind": kind, "parent_hash": current,
                       "base_draft_sha256": base, "candidate_draft_sha256": candidate_sha,
                       "operations": operations, "terminal": False, "status": "started"}
            _write(receipt_path, _sealed(receipt, "receipt_sha256"))
            missing = sorted(REQUIRED_FIELDS - set(contract))
            wrong_types = sorted(key for key in PATCH_ROOTS & set(contract)
                if not isinstance(contract[key], str if key == "representation_summary" else
                                  dict if key in OBJECT_FIELDS else list))
            try:
                result = ({"ok": False, "error": "contract requires all declared top-level fields",
                           "representation_errors": [f"contract requires {field}" for field in missing]
                               + [f"contract {field} has invalid top-level type" for field in wrong_types]}
                          if missing or wrong_types else validate(deepcopy(contract)))
                if not isinstance(result, dict):
                    raise ValueError("Invalid validation result")
            except Exception:
                result = {"ok": False, "error": "contract_validation_exception_requires_reconciliation"}
                receipt.update(status="attention_required", result=result)
                _write(receipt_path, _sealed(receipt, "receipt_sha256"))
                return result
            # Existing backend validators remain authoritative. Missing top-level
            # fields never replace a prior repairable head, even after a patch.
            accepted = result.get("ok") is True
            if accepted and missing:
                raise RuntimeError("Backend accepted structurally incomplete contract")
            errors = result.get("representation_errors") or result.get("errors") or [result.get("error")]
            errors = [_SECRET.sub("[redacted]", str(error)) for error in errors if error]
            advance = not missing and not wrong_types
            head_after = candidate_sha if advance else current
            status = "accepted" if accepted else "rejected"
            result = {**result, "draft_sha256": head_after, "candidate_draft_sha256": candidate_sha,
                      "base_draft_sha256": current, "draft_status": status,
                      "draft_head_advanced": advance, "missing_required_fields": missing,
                      "invalid_top_level_types": wrong_types,
                      "contract_edit_mode": "draft_patch_v1", "attempt_sha256": request_sha,
                      "next_step": None if accepted else "Inspect the repairable draft; patch its exact hash. Omitted fields are preserved only by patch_contract, never by save_contract."}
            # Receipt is durable before head publication. On an interrupted
            # transition the request is not silently executed a second time.
            receipt.update(terminal=True, status=status, result=result, head_after=head_after, validation_errors=errors)
            _write(receipt_path, _sealed(receipt, "receipt_sha256"))
            if advance:
                self._publish_head(receipt)
            return result
