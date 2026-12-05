"""Tests for JWT authentication endpoints and Pydantic validation."""

from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase


class AuthEndpointsTests(APITestCase):
    def test_register_login_refresh_and_me_flow(self) -> None:
        register_url = reverse("auth-register")
        register_payload = {
            "username": "alice_twin",
            "email": "alice@example.com",
            "password": "StrongPassword123!",
            "first_name": "Alice",
            "last_name": "Twin",
        }
        reg_res = self.client.post(register_url, register_payload, format="json")
        self.assertEqual(reg_res.status_code, status.HTTP_201_CREATED)
        self.assertIn("access", reg_res.data)
        self.assertIn("refresh", reg_res.data)
        self.assertEqual(reg_res.data["user"]["username"], "alice_twin")

        # Duplicate registration returns 409
        dup_res = self.client.post(register_url, register_payload, format="json")
        self.assertEqual(dup_res.status_code, status.HTTP_409_CONFLICT)

        # Login with created credentials
        login_res = self.client.post(
            reverse("auth-login"),
            {"username": "alice_twin", "password": "StrongPassword123!"},
            format="json",
        )
        self.assertEqual(login_res.status_code, status.HTTP_200_OK)
        access = login_res.data["access"]
        refresh = login_res.data["refresh"]

        # Access /api/auth/me/ without token -> 401
        me_url = reverse("auth-me")
        unauth_res = self.client.get(me_url)
        self.assertEqual(unauth_res.status_code, status.HTTP_401_UNAUTHORIZED)

        # Access /api/auth/me/ with Bearer token -> 200
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {access}")
        me_res = self.client.get(me_url)
        self.assertEqual(me_res.status_code, status.HTTP_200_OK)
        self.assertEqual(me_res.data["username"], "alice_twin")
        self.assertEqual(me_res.data["email"], "alice@example.com")

        # Refresh access token
        refresh_res = self.client.post(
            reverse("auth-refresh"),
            {"refresh": refresh},
            format="json",
        )
        self.assertEqual(refresh_res.status_code, status.HTTP_200_OK)
        self.assertIn("access", refresh_res.data)

    def test_register_rejects_invalid_pydantic_input(self) -> None:
        res = self.client.post(
            reverse("auth-register"),
            {"username": "ab", "email": "not-an-email", "password": "short"},
            format="json",
        )
        self.assertEqual(res.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("errors", res.data)
