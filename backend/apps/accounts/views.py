from __future__ import annotations

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.shortcuts import redirect, render
from django.urls import reverse


def _safe_next_url(request, default_url_name: str):
    candidate = (request.POST.get("next") or request.GET.get("next") or "").strip()
    if candidate.startswith("/"):
        return candidate
    return default_url_name


def _post_login_redirect(user: User):
    return "dashboard:admin_dashboard" if user.is_staff else "public_portal:user_dashboard"


def _build_unique_username_from_email(email: str) -> str:
    base = (email.split("@", 1)[0] or "user").strip().lower()
    base = "".join(ch for ch in base if ch.isalnum() or ch in {"_", "."}) or "user"
    username = base
    index = 1
    while User.objects.filter(username=username).exists():
        index += 1
        username = f"{base}{index}"
    return username


def login_view(request):
    if request.user.is_authenticated:
        return redirect(_post_login_redirect(request.user))

    if request.method == "POST":
        email = (request.POST.get("email") or "").strip().lower()
        password = request.POST.get("password") or ""

        if not email or not password:
            messages.error(request, "Email and password are required.")
            return render(request, "auth/login.html")

        user_obj = User.objects.filter(email__iexact=email).first()
        username = user_obj.username if user_obj else email
        user = authenticate(request, username=username, password=password)
        if not user:
            messages.error(request, "Invalid credentials. Please try again.")
            return render(request, "auth/login.html")

        login(request, user)
        remember = request.POST.get("remember")
        if remember:
            request.session.set_expiry(60 * 60 * 24 * 30)
        else:
            request.session.set_expiry(0)

        redirect_target = _safe_next_url(request, _post_login_redirect(user))
        return redirect(redirect_target)

    return render(request, "auth/login.html")


def register_view(request):
    if request.user.is_authenticated:
        return redirect(_post_login_redirect(request.user))

    if request.method == "POST":
        full_name = (request.POST.get("full_name") or "").strip()
        email = (request.POST.get("email") or "").strip().lower()
        role = (request.POST.get("role") or "PUBLIC").strip().upper()
        password = request.POST.get("password") or ""
        confirm_password = request.POST.get("confirm_password") or ""

        if role == "ADMIN":
            messages.error(
                request,
                "Traffic Authority accounts are created by the system administrator. Please use the login page.",
            )
            return render(request, "auth/register.html")

        if not full_name or not email or not password:
            messages.error(request, "Full name, email, and password are required.")
            return render(request, "auth/register.html")

        if password != confirm_password:
            messages.error(request, "Password and confirm password do not match.")
            return render(request, "auth/register.html")

        if User.objects.filter(email__iexact=email).exists():
            messages.error(request, "An account with this email already exists.")
            return render(request, "auth/register.html")

        username = _build_unique_username_from_email(email)
        user = User.objects.create_user(
            username=username,
            email=email,
            password=password,
        )

        name_parts = full_name.split(" ", 1)
        user.first_name = name_parts[0]
        user.last_name = name_parts[1] if len(name_parts) > 1 else ""
        user.is_staff = False
        user.save(update_fields=["first_name", "last_name", "is_staff"])

        messages.success(request, "Account created successfully. Please log in to continue.")
        login_url = reverse("accounts:login")
        next_path = reverse("public_portal:user_dashboard")
        return redirect(f"{login_url}?next={next_path}")

    return render(request, "auth/register.html")


def logout_view(request):
    logout(request)
    messages.info(request, "You have been logged out.")
    return redirect("public_portal:index")
