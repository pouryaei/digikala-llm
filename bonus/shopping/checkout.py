"""Human-in-the-loop checkout: a local mock receipt, never a payment or order API."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from threading import RLock
from time import monotonic, perf_counter
from uuid import uuid4

from .schemas import Candidate, Profile, Recommendation, Validation, ApprovedDraft, MockOrder
from .tools import check_candidate


class CheckoutError(ValueError):
    pass


def checkout_amount(candidate: Candidate, profile: Profile):
    """Return a usable historical amount/unit, or no preview."""
    if candidate.price_conflict:
        return None, None
    if profile.constraints.price_unit == "toman" or candidate.price_recorded is None:
        amount, unit = candidate.price_toman, "تومان (ثبت‌شده)"
    else:
        amount, unit = candidate.price_recorded, "واحد ثبت‌شده (نه لزوماً تومان)"
    return (amount, unit) if amount is not None and amount > 0 else (None, None)


class CheckoutSession:
    """Session-private, expiring state machine with exact draft binding.

    Only the harness binds a validated run. Approval is a distinct UI action;
    checkout is deliberately not registered as a model-callable tool.
    """
    def __init__(self, *, ttl=600, clock=monotonic):
        self.ttl = ttl
        self.clock = clock
        self.lock = RLock()
        self.reset()

    def reset(self):
        with self.lock:
            self.run_id = None
            self.snapshot = None
            self.profile = None
            self.products = {}
            self.draft = None
            self.order = None
            self.events = []
            self.expires_at = 0.

    def bind_run(self, run_id, snapshot, profile, decision, validation, candidates):
        with self.lock:
            self.reset()
            decision = Recommendation.model_validate(decision)
            validation = Validation.model_validate(validation)
            if not validation.passed or decision.status != "recommended":
                return
            self.profile = Profile.model_validate(profile)
            eligible = {decision.product_id, *decision.alternatives}
            self.products = {c.product_id: c for c in map(Candidate.model_validate, candidates)
                             if c.product_id in eligible and not check_candidate(c, self.profile.constraints)}
            self.run_id, self.snapshot = run_id, snapshot
            self.expires_at = self.clock() + self.ttl

    def eligible_products(self):
        with self.lock:
            if self.clock() >= self.expires_at:
                return []
            return [c.model_dump(mode="json") for c in self.products.values()
                    if checkout_amount(c, self.profile)[0] is not None]

    def _record(self, status, tool, started):
        self.events.append({"kind": "human", "agent": "Human Checkout", "tool": tool, "status": status,
                            "elapsed_ms": round((perf_counter()-started)*1000, 3)})

    def _fresh(self, snapshot):
        if not self.run_id or self.clock() >= self.expires_at or snapshot is None or snapshot != self.snapshot:
            if self.draft and self.draft["status"] == "pending_human":
                self.draft["status"] = "expired"
            raise CheckoutError("پیشنهاد منقضی شده یا داده تغییر کرده است؛ دوباره اجرا کنید.")

    def prepare(self, product_id, *, snapshot):
        started = perf_counter()
        with self.lock:
            self._fresh(snapshot)
            if self.order is not None:
                raise CheckoutError("برای این اجرا یک رسید آزمایشی ثبت شده است.")
            if type(product_id) is not int or product_id not in self.products:
                raise CheckoutError("فقط گزینه‌های تأییدشده قابل انتخاب هستند.")
            c = self.products[product_id]
            amount, unit = checkout_amount(c, self.profile)
            if amount is None or amount <= 0:
                raise CheckoutError("برای پیش‌نمایش، قیمت معتبر در دسترس نیست.")
            if self.draft and self.draft["status"] == "pending_human":
                if self.draft["product_id"] == product_id:
                    return deepcopy(self.draft)
                self.draft["status"] = "cancelled"
            self.draft = {"draft_id": uuid4().hex, "run_id": self.run_id, "product_id": product_id,
                          "title": c.title, "quantity": 1, "amount": amount, "price_unit": unit,
                          "status": "pending_human", "simulated": True, "external_transaction": False}
            self._record("pending_human", "prepare_mock_checkout", started)
            return deepcopy(self.draft)

    def cancel(self, draft_id):
        started = perf_counter()
        with self.lock:
            if not self.draft or self.draft["draft_id"] != draft_id or self.draft["status"] not in {"pending_human", "cancelled"}:
                raise CheckoutError("پیش‌نمایش قابل لغو نیست.")
            if self.draft["status"] != "cancelled":
                self.draft["status"] = "cancelled"
                self._record("cancelled", "human_rejection", started)
            return deepcopy(self.draft)

    def approve(self, draft_id, *, confirmed, snapshot):
        started = perf_counter()
        with self.lock:
            if confirmed is not True:
                raise CheckoutError("تأیید صریح انسان الزامی است.")
            if not self.draft or self.draft["draft_id"] != draft_id or self.draft["run_id"] != self.run_id:
                raise CheckoutError("پیش‌نمایش با اجرای جاری یکسان نیست.")
            # A repeat click can read the same receipt, never create a second.
            if self.order and self.draft["status"] == "mock_created":
                return deepcopy(self.order)
            self._fresh(snapshot)
            if self.draft["status"] != "pending_human":
                raise CheckoutError("پیش‌نمایش در وضعیت انتظار تأیید نیست.")
            if self.draft["product_id"] not in self.products:
                raise CheckoutError("گزینه دیگر تأییدشده نیست.")
            self.draft["status"] = "approved"
            self._record("approved", "human_approval", started)
            self.order = self._create_mock_order(ApprovedDraft.model_validate(self.draft)).model_dump(mode="json")
            self.draft["status"] = "mock_created"
            self._record("mock_created", "create_mock_order", started)
            return deepcopy(self.order)

    def _create_mock_order(self, approved: ApprovedDraft) -> MockOrder:
        """Side effect limited to this private in-memory demo receipt."""
        if not self.draft or self.draft["status"] != "approved" or approved.model_dump() != self.draft:
            raise CheckoutError("Approval gate not satisfied")
        return MockOrder.model_validate({**approved.model_dump(), "mock_order_id": "MOCK-" + uuid4().hex[:12].upper(),
                "status": "mock_created", "created_at": datetime.now(timezone.utc).isoformat(),
                "payment_processed": False, "external_transaction": False})
