# VeriFYD Rewards Shop — isolated integration

Backend draft: use the existing authenticated trust rank API; all routes mounted beneath
`/trust-voice/ranks/shop`. `RewardsShop.jsx` is a reusable React component, not yet placed in the Hostinger source.
Add a Shop tab to the current signed-in Therapy, Classroom and Circle layouts. Pass their real current
identity key and current authenticated, revocable Trust Voice session. Mount profileOnly in each user's own
profile only; don't expose balances in shared/contact profiles, classroom rosters, public trust cards, or therapist client profiles.
No authentication changes, no new storage, no cross-app token copying. Native webview should remain in-app.
Signed out or ineligible users must not submit.

## Launch gates
- `VERIFYD_REWARDS_SHOP_ENABLED` defaults off; leave off until approved.
- `VERIFYD_CIRCLE_RANKING_ENABLED` must already be on. The shop reads existing server-verified rank awards.
- `VERIFYD_REWARDS_SHOP_PILOT_IDS` must contain only approved synthetic identities in the first pilot.
- `VERIFYD_REWARDS_SHOP_ADMIN_IDS` must identify trusted fulfillment operators only. Admins list requests by status and move them requested → approved → fulfilled, or decline and release reservations. Owner cancellation is available before approval.
- `VERIFYD_REWARDS_SHOP_PUBLIC_ENABLED` would grant all qualifying persistent authenticated identities access; do not enable until the user confirms budget, eligibility, minors/guardian consent, accessibility and fulfillment/review policy.
- Every SKU starts stock=0 and disabled. Before stocking, confirm the specific variant, unobstructed photo rights, age suitability, applicable product-safety documentation, actual total landed cost per unit less than $10, shipping, quantity, and local inventory. No live purchases or supplier messages.
- Add actual approved photo files under backend static/rewards-shop/; the operator must attest review and enter the path and landed cost (cents). Set available stock only after physical verification. Generated concept photos are preview-only.
- No personal/shipping information or automated notifications, ordering, payments, transfers or supplier calls. For physical distribution, adopt reviewed private adult/guardian consent and fulfillment procedures separately. Never pass a child's or patient's information to a marketplace.
- Production release requires passing disposable PostgreSQL tests and authenticated app tests, release scope verification, separate review of shared Hostinger draft, rollback and explicit enablement. Current Hostinger project has other changes, do not publish the entire draft automatically.
- Profile: lifetime earned points remain unchanged; used = pending/approved reserved + fulfilled; available = earned - used, floor zero; reserved released once on cancel or decline. Rank card and Nova milestones untouched.
- Request history and balances must be private. The signed-in operator route returns only internal identity ID and order metadata, no address, clinical, school or payment data.

## Sources (advertised merchandise prices, not quotes)
Checked Dec 29 2026 via Alibaba index / product pages. Exact landed costs, variant, shipping and availability are not confirmed; do not present as stocked. All candidate minimums 10 units.
- A5 notebook, Sheng Kang: $0.70–0.78, 10 pieces: https://www.alibaba.com/product-detail/High-Quality-Custom-LOGO-PU-Notebook_1601713464851.html (catalog evidence https://www.alibaba.com/resources/wholesale-en/a5-notebooks.html; direct detail unreadable).
- Mini colored pencil set, Sheng Kang: $0.20–0.53, 10 pieces: https://www.alibaba.com/product-detail/6-color-12-color-Mini-Colored_1601743908279.html (variant price subject to confirmation).
- Animal sliding puzzle, Yiwu Yuyang: $0.30–0.38, 10 pieces, observed $0.38 starting tier: https://www.alibaba.com/product-detail/Animal-Sliding-Puzzle-Huarongdao-Maze-Educational_1601900143925.html.
- A4 spiral sketchpad, Yiwu Xinyi: $1.45–2.10, 10 pieces: https://www.alibaba.com/product-detail/A4-60-Pages-160gsm-Sketchpad-Spiral_1600717863761.html (catalog evidence https://www.alibaba.com/picks/art-supplies-for-drawing.html; direct detail unreadable).
- Drawing activity kit, Shenzhen Huiboxin: $1.90–2.30, 10 pieces, observed $2.30 starting tier: https://www.alibaba.com/product-detail/86pcs-Children-Pencil-Drawing-Tools-Painting_1601261465686.html (standard stock, not customization).
K–12 suggestions: notebook grades 4–12; colored pencils K–8 only after age/material review; sliding puzzle grades 3–8 only after age/small-parts review; sketchbook K–12; drawing kit grades 3–12 after age/material review. Grade bands are suggested activity fit, not certified safety ratings. Avoid loose magnets, button batteries, sharp or detachable components, and age-inappropriate materials. Do not use trust points/badges to make purchases compulsory for schoolwork or therapy.

All five point prices are proposals (150,100,125,250,400). Source ranges are administrative only.
