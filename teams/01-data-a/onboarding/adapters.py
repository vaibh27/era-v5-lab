"""Bounded reads of immutable Hub assets; credentials and source text stay local."""
from __future__ import annotations

import gzip
import io
import json
import re
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen, build_opener, HTTPRedirectHandler


class HubRedirectHandler(HTTPRedirectHandler):
    """Never forward a Hub bearer token to a CDN or another origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != 'https':
            raise AdapterError('non-HTTPS Hub redirect refused')
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
            redirected.remove_header('Authorization')
        return redirected


class AdapterError(ValueError):
    pass


class TransferBudget:
    def __init__(self, limit):
        self.limit, self.reserved = limit, 0

    def reserve(self, count):
        if count > self.limit - self.reserved:
            raise AdapterError('batch remote byte budget exceeded')
        self.reserved += count


def hub_url(hub, revision, path):
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise AdapterError('immutable Hub revision required')
    if path.startswith('/') or '..' in path.split('/') or '\\' in path:
        raise AdapterError('unsafe asset path')
    return f'https://huggingface.co/datasets/{hub}/resolve/{revision}/{quote(path, safe="/")}'


class RangeFile(io.RawIOBase):
    """Seekable file with a strict cumulative transfer budget, including footer reads."""

    def __init__(self, url, budget=32 * 1024 * 1024, shared_budget=None, *, token=None):
        if token and (urlsplit(url).scheme != 'https' or urlsplit(url).netloc != 'huggingface.co'):
            raise AdapterError('authenticated reads require the HTTPS Hub origin')
        self._token = token
        self._open = build_opener(HubRedirectHandler()).open if token else urlopen
        self.url, self.budget, self.transferred, self.position = url, budget, 0, 0
        self.shared_budget = shared_budget
        self.size = None
        self._range(0, 1)

    def _range(self, start, count):
        if count > self.budget - self.transferred:
            raise AdapterError('remote byte budget exceeded')
        if self.shared_budget is not None:
            self.shared_budget.reserve(count)
        # A distinct query prevents proxies reusing a previous Range response.
        url = self.url + f'?b2_range={start}-{start + count - 1}'
        headers = {'Range': f'bytes={start}-{start + count - 1}', 'Accept-Encoding': 'identity'}
        if self._token:
            headers['Authorization'] = f'Bearer {self._token}'
        request = Request(url, headers=headers)
        with self._open(request, timeout=30) as response:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            if response.status != 206 or not match:
                raise AdapterError('server did not honor bounded range request')
            first, last, total = map(int, match.groups())
            if first != start or last != min(start + count, total) - 1:
                raise AdapterError('incorrect remote range')
            if self.size is not None and total != self.size:
                raise AdapterError('remote size changed')
            self.size = total
            raw = response.read(count + 1)
            self.transferred += len(raw)
            if len(raw) != last - first + 1:
                raise AdapterError('truncated remote range')
            return raw

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if whence not in (0, 1, 2) or position < 0:
            raise AdapterError('invalid seek')
        self.position = position
        return position

    def read(self, size=-1):
        count = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if count <= 0:
            return b''
        raw = self._range(self.position, count)
        self.position += len(raw)
        return raw

    def readinto(self, buffer):
        raw = self.read(len(buffer))
        buffer[:len(raw)] = raw
        return len(raw)


def jsonl_rows(stream, *, max_line_bytes=4 * 1024 * 1024):
    while True:
        line = stream.readline(max_line_bytes + 1)
        if not line:
            return
        if len(line) > max_line_bytes:
            raise AdapterError('JSONL line exceeds byte bound')
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            raise AdapterError('invalid JSONL record; text suppressed') from None
        if not isinstance(row, dict):
            raise AdapterError('JSONL record must be an object')
        yield row


def remote_rows(hub, revision, path, fields, limit, *, budget=32 * 1024 * 1024, shared_budget=None,
                authenticated=False, row_group=None):
    """Read a prefix, never an implicit full download. Return rows plus transfer evidence."""
    if type(limit) is not int or not 0 < limit <= 1000:
        raise AdapterError('remote sample limit must be 1..1000')
    if row_group is not None and (type(row_group) is not int or row_group < 0 or not path.endswith('.parquet')):
        raise AdapterError('row-group selection requires a nonnegative Parquet row-group index')
    import itertools
    token = hub_token() if authenticated else None
    with RangeFile(hub_url(hub, revision, path), budget, shared_budget, token=token) as raw:
        if path.endswith('.parquet'):
            import pyarrow.parquet as pq
            with pq.ParquetFile(raw) as reader:
                if not set(fields) <= set(reader.schema_arrow.names):
                    raise AdapterError('mapped fields absent from Parquet schema')
                provenance = {'metadata', 'url', 'username', 'user_url', 'license', 'licenses', 'repo_name', 'id', 'blob_id',
                              'source', 'path', 'language', 'lang', 'ext', 'hexsha',
                              'max_stars_repo_path', 'max_stars_repo_name', 'max_stars_repo_licenses',
                              'repo', 'issue_id', 'issue_number'}
                columns = sorted(set(fields) | (provenance & set(reader.schema_arrow.names)))
                if row_group is not None and row_group >= reader.num_row_groups:
                    raise AdapterError('selected Parquet row group is absent')
                groups = [row_group] if row_group is not None else None
                offset = sum(reader.metadata.row_group(i).num_rows for i in range(row_group or 0))
                iterator = (r for batch in reader.iter_batches(batch_size=limit, columns=columns, row_groups=groups)
                            for r in batch.to_pylist())
                rows = list(itertools.islice(iterator, limit))
        else:
            stream = io.BufferedReader(raw, buffer_size=64 * 1024)
            if path.endswith(('.gz', '.gzip')):
                stream = gzip.GzipFile(fileobj=stream)
            elif path.endswith(('.zst', '.zstd')):
                # PyArrow is already required by conversion and includes zstd;
                # no separate decompressor package or full download is needed.
                import pyarrow as pa
                stream = io.BufferedReader(pa.CompressedInputStream(stream, 'zstd'))
            elif not path.endswith('.jsonl'):
                raise AdapterError('unsupported asset format')
            try:
                rows = list(itertools.islice(jsonl_rows(stream), limit))
                transferred, size = raw.transferred, raw.size
            finally:
                stream.close()
            return rows, {'remote_bytes_read': transferred, 'remote_asset_bytes': size,
                          'selection': 'prefix; not representative', 'asset_path': path}
        evidence = {'remote_bytes_read': raw.transferred, 'remote_asset_bytes': raw.size,
                    'selection': 'prefix; not representative', 'asset_path': path}
        if row_group is not None:
            evidence.update(row_group=row_group, upstream_row_offset=offset,
                            selection='prefix of selected row group; not representative')
        return rows, evidence


def hub_token():
    from huggingface_hub import get_token
    token = get_token()
    if not token:
        raise AdapterError('authenticated Hub read requires a saved login or HF_TOKEN')
    return token


def render_messages(row, mapping):
    """Render the problem and complete user/assistant/tool trajectory without execution.

    Only an initial user turn exactly equal to problem is redundant. Instructions,
    follow-up questions, tool-call JSON and tool outputs are retained with labels.
    Author and URL columns are never read into the document text.
    """
    if mapping['fields'] != ['problem', 'messages']:
        raise AdapterError('messages adapter requires problem/messages fields')
    problem, messages = row.get('problem'), row.get('messages')
    if not isinstance(problem, str) or not problem.strip() or not isinstance(messages, list) or not messages:
        raise AdapterError('missing problem or messages; source text suppressed')
    parts = [problem]
    answered = False
    for index, message in enumerate(messages):
        role = message.get('role') if isinstance(message, dict) else None
        if role not in ('user', 'assistant', 'tool'):
            raise AdapterError('messages adapter supports user, assistant and tool turns only')
        if role in ('user', 'tool'):
            value = message.get('content')
            if not isinstance(value, str) or (role == 'user' and not value.strip()):
                raise AdapterError('non-string or blank user/tool text; source text suppressed')
            if role == 'user':
                if index != 0 or value != problem:
                    parts.append('User:\n' + value)
            else:
                call_id = message.get('tool_call_id')
                if call_id is not None and not isinstance(call_id, str):
                    raise AdapterError('non-string tool call identifier; source text suppressed')
                parts.append('Tool output' + (' [' + call_id + ']' if call_id else '') + ':\n' + value)
            continue
        for key in ('reasoning_content', 'content'):
            value = message.get(key)
            if value is not None and not isinstance(value, str):
                raise AdapterError('non-string message text; source text suppressed')
            if value and value.strip():
                parts.append(value)
                answered = True
        calls = message.get('tool_calls')
        if calls:
            if not isinstance(calls, list) or any(not isinstance(call, dict) for call in calls):
                raise AdapterError('invalid tool calls; source text suppressed')
            try:
                rendered = json.dumps(calls, ensure_ascii=False, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError):
                raise AdapterError('non-serializable tool calls; source text suppressed') from None
            parts.append('Assistant tool calls:\n' + rendered)
    if not answered:
        raise AdapterError('messages contain no assistant text')
    return mapping.get('separator', '\n\n').join(parts)


def render_record(row, mapping):
    """Explicit adapters only; do not silently choose among plausible text fields."""
    if mapping.get('adapter', 'text') == 'messages':
        return render_messages(row, mapping)
    fields = mapping['fields']
    values = [row.get(k) for k in fields]
    if not all(isinstance(v, str) for v in values):
        raise AdapterError('missing or non-string mapped text; source text suppressed')
    if mapping.get('adapter', 'text') == 'commit':
        # Empty old/new contents are legitimate additions/deletions. Preserve boundaries.
        if fields != ['message', 'old_contents', 'new_contents']:
            raise AdapterError('commit adapter requires message/old_contents/new_contents')
        return '\n\n'.join(f'{label}\n{value}' for label, value in
                             zip(('Commit message:', 'Before:', 'After:'), values))
    allow_blank = mapping.get('allow_blank', False)
    if type(allow_blank) is not bool or (allow_blank and len(fields) != 1):
        raise AdapterError('blank text requires an explicit single-field mapping')
    if (mapping.get('adapter', 'text') != 'text' or not values
            or (not allow_blank and any(not v.strip() for v in values))):
        raise AdapterError('invalid text mapping or blank source text')
    return mapping.get('separator', '\n\n').join(values)
