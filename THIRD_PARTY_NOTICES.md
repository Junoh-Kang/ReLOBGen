# Third-Party Notices

This repository contains a first-party port of code derived from LOBS5:

```text
Repository  https://github.com/peernagy/LOBS5
Commit      6997223a4099bd6d96ee5e999c42c1a64622a083
License     MIT
Citation    Generative AI for End-to-End Limit Order Book Modelling
```

LOBS5 itself is a fork of the original S5 repository:

```text
Repository  https://github.com/lindermanlab/S5
```

`relobgen/models/marketgpt.py` is a JAX/Flax port of MarketGPT.
The original model remains pinned for equivalence tests.

```text
Repository  https://github.com/aaron-wheeler/MarketGPT
Commit      070c3ad6d10877fcb9651ba9f7affefdbf68320c
Path        third_party/MarketGPT (unmodified submodule, used by tests)
License     MIT, Copyright (c) 2024 aaron-wheeler
Citation    MarketGPT: Developing a Pre-trained transformer (GPT) for
            Modeling Financial Time Series (arXiv:2411.16585)
```

This repository also references two external projects as pinned git
submodules. Each submodule points to a fork that adds modifications on top of
an upstream commit. Neither upstream repository specifies a license, so the
MIT license of this repository does not apply to the submodule contents; they
remain subject to their upstream authors' terms.

AlphaTrade, used for order-book realization during rollouts:

```text
Upstream    https://github.com/KangOxford/AlphaTrade
Base        3241a2a7b676c7fdc6db55b4daa7f602f092b86b
Fork        https://github.com/Junoh-Kang/AlphaTrade (branch relobgen)
Commit      ec2c953e88c55b3193388c0c62c3ab5ed56fbb08
Path        third_party/AlphaTrade
Changes     Expose replay mutation slots
License     None specified upstream.
```

LOB-Bench, used for rollout evaluation:

```text
Upstream    https://github.com/peernagy/lob_bench
Base        276baf3039bf7630b555891b9d04ad49a92b3356
Fork        https://github.com/Junoh-Kang/lob_bench (branch relobgen)
Commit      58b41f93fe5e91c2c05f4e14ff65e63d87701e68
Path        third_party/lob_bench
Changes     In-memory benchmark runner, cached and vectorized scoring,
            non-finite score handling
License     None specified upstream.
```

The upstream LOBS5 license text is:

```text
MIT License

Copyright (c) 2022 Linderman Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The upstream MarketGPT license text is

```text
MIT License

Copyright (c) 2024 aaron-wheeler

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
