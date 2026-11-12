# Security and resource control

- The GitHub repo remains private; do not make it public or change branch protection without owner-level governance agreement.
- No cloud billing activation, external model deployment, paid teacher usage, secret export, or API call using the owner's credentials without their explicit authorization.
- Keep local keys in platform secret stores or ignored `.env` files. Never request that the owner paste a password into GitHub issues or PR comments.
- Agents may write code autonomously but are not given authority to publish private training sets or spend money.
- GitHub Actions is a best-effort code-quality gate, **not an ML training budget**. CPU tests are short, bounded and deterministic; expensive runs belong in explicitly authorized Colab/compute sessions.
- Supply chain: no dependencies from unverified arbitrary Git URLs, pin/check critical runtime versions for releases, avoid executing generated teacher scripts without review.
- All held-out datasets and protected seed sets are read-only and must not be used for adaptive training decisions.
