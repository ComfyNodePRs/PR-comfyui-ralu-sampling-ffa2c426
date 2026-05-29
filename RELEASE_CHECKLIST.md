# Release Checklist

- [ ] Add a license.
- [ ] Decide whether this repository is public or private.
- [ ] Confirm model licenses and add links instead of uploading weights.
- [ ] Run `find . -size +20M -type f` and inspect any large file before pushing.
- [ ] Run a secret scan, for example:

```bash
rg -n -i 'api[_-]?key|secret|password|authorization|bearer|x-amz|token' .
```

- [ ] Run syntax checks:

```bash
python -m py_compile sd3-flux-ralu-experiments/*.py sd3-flux-ralu-experiments/scripts/*.py
```

- [ ] Verify the Qwen patch applies to the documented base commit.
- [ ] Verify ComfyUI imports the custom nodes after copying/symlinking the folder.

