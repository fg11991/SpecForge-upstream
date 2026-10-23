"""Offline SGLang capture backend for sglang 0.5.14, kept as it was.

The Ascend stack this fork trains on runs sglang 0.5.14, while the parent
package tracks upstream's 0.5.18 API (``ModelRunner(ps=ParallelState)``,
keyword-only ``ForwardBatch.init_new``, ``Req.set_extend_range``). These
modules are the backend as of the last 0.5.14-only revision; change them only
for 0.5.14 fixes. ``specforge.offline_capture.sglang_backend`` picks this
package when the installed sglang is 0.5.14.
"""
