# Auth email for production

**Current setup:** email confirmation is OFF. Sign-up works at once and sends
no email. The chosen stopgap is **Gmail SMTP**: it is free and reaches any
user, but it sends from the Gmail address and is not for a real product. A
Resend account and API key already exist (see below), but Resend still needs
one domain that you own before it can send to real users. Until custom SMTP is
added, two limits stay:

- Password reset emails reach only Supabase team addresses. Other users cannot
  reset a forgotten password by email. They need an admin or support to help.
- Sign-up and sign-in still work, but email addresses are not verified.

Add custom SMTP before public launch. The steps are below.

Supabase Auth sends sign-up confirmations, password resets and email-change
links. The built-in sender is for tests only:

- 2 emails per hour for the whole project.
- It sends only to email addresses on the Supabase project team.
- No delivery guarantee.

When email confirmation is on, real users cannot sign up with the built-in
sender. The project currently has confirmation **off** so sign-up works. Turn
it on only after a custom sender is ready (see the checklist below).

## The four options

| Option | Cost | Needs a domain you own | Works for any user | Notes |
| --- | --- | --- | --- | --- |
| **Resend SMTP** (recommended) | Free: 3,000/month, 100/day | Yes | Yes | Simple SMTP setup, good delivery, Supabase integration |
| **Brevo SMTP** | Free: 300/day | Yes | Yes | EU-based, larger free daily limit |
| **Amazon SES** | $0.16 per 1,000 | Yes | Yes (after sandbox exit) | Cheapest at scale, most setup work |
| **Gmail SMTP** (app password) | Free, about 500/day | No | Yes | Sends from your Gmail address; not for a real product |

Resend and Brevo both refuse free mail domains such as `@gmail.com`. A verified
domain is mandatory. A `.com` or `.in` domain costs about ₹700–1,200 per year.

`smtp.resend.com` settings:

- Port: 465 (TLS) or 587 (STARTTLS)
- Username: `resend`
- Password: your Resend API key (`re_...`)
- Sender: `no-reply@mail.yourdomain.com`

## Gmail SMTP (chosen stopgap)

Gmail SMTP needs a Google **app password**. It is not the normal Gmail
password. Steps:

1. Turn on 2-Step Verification for the Google account.
2. Open <https://myaccount.google.com/apppasswords>.
3. Create an app password named `FarmGenius`. Copy the 16 characters.
4. Set these values in Supabase (Authentication → Emails → SMTP Settings):

   | Field | Value |
   | --- | --- |
   | Sender email | `panjiyardipesh123@gmail.com` |
   | Sender name | `FarmGenius` |
   | Host | `smtp.gmail.com` |
   | Port | `465` |
   | Username | `panjiyardipesh123@gmail.com` |
   | Password | the 16-character app password |

5. Save, then turn email confirmation on (Authentication → Sign In /
   Providers → Confirm email).
6. Raise Authentication → Rate Limits → "Emails sent" above 30 per hour if
   needed.

Limits and risks:

- About 500 recipients per day for a free Gmail account.
- The sender is a personal Gmail address. Some users may not trust it, and
  Google can limit or block bulk mail.
- If the app password leaks, anyone can send mail as that account. Revoke it
  at the same page when you move to Resend.
- Gmail rewrites the From address to the account address, so the sender email
  must be the Gmail address itself.

Move to Resend as soon as you have a domain. The steps are below.

## Resend: what is already done and what is left

Checked on 9 December 2026 with the existing Resend key (it is in
`../Portfolio/portfolio/.env` as `EMAIL_API_KEY`, account owner
`juisch20220011014@gmail.com`):

- The key works. A test email to the account owner address was accepted
  (message id returned).
- The account is on the **free plan**: 100 emails per day, 3,000 per month,
  3 verified domains, full production access, no approval step.
- The account has **no verified domain** yet.
- A send to any other address fails with 403: "You can only send testing
  emails to your own email address."
- A free public domain such as `farmgenius.is-a.dev` is refused with 422:
  "We don't allow free public domains."

So the only missing piece is a domain you own. A `.xyz` or `.in` domain costs
about ₹100–800 for the first year. This is a one-time purchase, not a monthly
subscription. The free plan covers it.

After you have the domain, run:

```bash
RESEND_API_KEY=re_... python scripts/resend_setup.py --domain mail.yourdomain.com
```

The script prints the MX and TXT records. Add them at your DNS host, then run
`--status` until the domain shows `verified`. Then do steps 6–8 below.

## Steps for Resend (recommended)

1. Buy a domain (Cloudflare, Namecheap, GoDaddy, or Vercel Domains).
2. Add the domain to Vercel so the app has a real URL. Set
   `VITE_API_URL` and the Supabase project `site_url` to that URL.
3. Add `mail.yourdomain.com` as a domain in Resend and copy its SPF and DKIM
   records into your DNS (or use `scripts/resend_setup.py`).
4. Wait until Resend shows the domain as **Verified**.
5. Use an API key with sending access. The existing key works; create a new
   one if you want a key that is separate from the Portfolio project.
6. In Supabase: Authentication → Emails → SMTP Settings. Enable custom SMTP:
   - Host `smtp.resend.com`, port `465`, username `resend`, password = API key.
   - Sender email: `no-reply@mail.yourdomain.com` (on the verified domain).
   - Sender name: `FarmGenius`.
7. Send a test to an address outside the team. Check it arrives and that
   SPF and DKIM pass in the message headers.
8. Add a DMARC record: `v=DMARC1; p=none; rua=mailto:dmarc@yourdomain.com`.
   Move to `p=quarantine` after a few clean weeks.

The free Resend plan allows 3 verified domains and 100 emails per day, which is
enough for early users. Raise it only when sign-up volume grows.

## Switch-on checklist

Do these after step 7 works:

- [ ] Authentication → Sign In / Providers → **Confirm email** on.
- [ ] Authentication → Rate Limits: raise "Emails sent" above 30/hour as needed.
- [ ] Authentication → Emails → Templates: add the FarmGenius name and links
      to the confirmation and recovery emails.
- [ ] Add CAPTCHA (Cloudflare Turnstile, free) before public launch. Create the
      widget, add the site key to the SPA, pass `captchaToken` in
      `signUp`, `signInWithPassword` and `resetPasswordForEmail`, deploy, then
      enable CAPTCHA in Supabase. Enabling it first blocks all sign-ins.
- [ ] Keep the auth redirect allow list tight (site URL plus localhost for dev).
- [ ] Confirm the app shows "Resend confirmation email" when a user tries to
      sign in before confirming.

## Verify the setup

1. Sign up with a new address that is not on the Supabase team.
2. The email must arrive within a minute. Check SPF, DKIM and DMARC pass.
3. Open the link and finish sign-up.
4. Request a password reset and use the link.
5. In Supabase logs, check Auth → Logs for `mail.send` errors.

## If Gmail SMTP is used as a stopgap

Create a Google app password (needs 2-step verification), then set host
`smtp.gmail.com`, port `465`, username = the Gmail address, password = the app
password. The sender is the Gmail address. Google limits free Gmail to about
500 recipients per day and does not support this for bulk or commercial mail.
Treat it as temporary.
