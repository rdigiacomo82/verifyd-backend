# Pending reviews on the VeriFYD owner dashboard

This React component connects the authenticated vfvid.com/admin page to the aggregate report in trust_voice_admin.py and to the existing Handle reviewer API. The website is built separately in Hostinger. The Python service only serves the APIs.

## Dashboard integration

1. Copy AdminReviews.jsx into the dashboard components folder. Import useAdminReviews, ReviewSummary, PendingBadge and HandleReviews. Use one instance of the hook per dashboard.
2. Call `const reviews = useAdminReviews(authenticated ? adminKey : '')` at component scope using the authenticated owner key held in memory. Render components only after successful login. Clear the key and unmount the entire reviewer panel on logout.
3. Add `<ReviewSummary reviews={reviews} onOpen={selectProduct} />` near the existing product navigation. Map the canonical keys handle, safety, classroom, therapy, circle and shop to the existing tab selectors. Support the section=handle query on the owner dashboard. Preserve other deep links.
4. Add `<PendingBadge reviews={reviews} app="handle" />` to the Handle tab. Repeat for each corresponding product and mobile navigation control with its own canonical key. Render `<HandleReviews reviews={reviews} />` at the top of the selected Handle section. Keep the existing registration report underneath.
5. Call `reviews.refresh()` after successful decisions in the other product sections. Counts also refresh on return to the page and every minute while visible. A plus sign denotes a lower bound when a queue is unavailable.

## Review boundaries

The owner key is only sent in the header for the aggregate report. Reviewing applications requires a separate reviewer password and a six-digit code. The session expires after ten minutes. Locking or leaving the section clears case data and requests session invalidation. Existing product-specific permissions still govern decisions.

## Checks before release

Use simulated responses with fictional cases. Verify signed-out privacy, correct tab routing, partial counts, zero hidden badges, 60-second refresh, password and code errors, cancellation, approval, requests for more information, rejection, stale decisions, expiry, and logout. Check desktop and narrow layouts. Avoid decisions on live records during testing.
