# A3 host build compatibility headers

The `format` shim implements the subset used by DeepEP and DeepJIT for older
C++ standard libraries. When the toolchain provides `<format>`, the shim
forwards to that header.

The headers in `elfutils/` and `gelf.h`, `libelf.h`, and `nlist.h` come from
elfutils. Their copyright and license notices are preserved in each header.
The corresponding GNU license texts are included in this directory.
