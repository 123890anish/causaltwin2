"""Authentication views with Pydantic validation, ORM safety, and Logfire spans."""

from __future__ import annotations

from django.contrib.auth import authenticate, get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError as DjangoValidationError
from pydantic import ValidationError as PydanticValidationError
from rest_framework import status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.exceptions import TokenError
from rest_framework_simplejwt.tokens import RefreshToken

from accounts.schemas import LoginInput, RefreshInput, RegisterInput, UserOut
from config.logging import traced_span

User = get_user_model()


def _validation_error_response(exc: PydanticValidationError) -> Response:
    return Response(
        {
            "detail": "Validation failed.",
            "errors": exc.errors(include_url=False, include_context=False),
        },
        status=status.HTTP_400_BAD_REQUEST,
    )


class RegisterView(APIView):
    permission_classes = [AllowAny]

    def post(self, request: Request) -> Response:
        with traced_span("auth.register"):
            try:
                payload = RegisterInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return _validation_error_response(exc)

            if User.objects.filter(username=payload.username).exists():
                return Response(
                    {"detail": "Username is already taken."},
                    status=status.HTTP_409_CONFLICT,
                )
            if User.objects.filter(email=payload.email).exists():
                return Response(
                    {"detail": "Email is already registered."},
                    status=status.HTTP_409_CONFLICT,
                )

            try:
                validate_password(payload.password)
            except DjangoValidationError as exc:
                return Response(
                    {"detail": " ".join(exc.messages)},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            user = User.objects.create_user(
                username=payload.username,
                email=payload.email,
                password=payload.password,
                first_name=payload.first_name,
                last_name=payload.last_name,
            )

            refresh = RefreshToken.for_user(user)
            with traced_span("auth.register.success", user_id=user.id):
                return Response(
                    {
                        "access": str(refresh.access_token),
                        "refresh": str(refresh),
                        "user": UserOut.model_validate(user).model_dump(mode="json"),
                    },
                    status=status.HTTP_201_CREATED,
                )


class LoginView(APIView):
    permission_classes = [AllowAny]

    def post(self, request: Request) -> Response:
        with traced_span("auth.login"):
            try:
                payload = LoginInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return _validation_error_response(exc)

            user = authenticate(
                request,
                username=payload.username,
                password=payload.password,
            )
            if user is None or not user.is_active:
                return Response(
                    {"detail": "Invalid credentials."},
                    status=status.HTTP_401_UNAUTHORIZED,
                )

            refresh = RefreshToken.for_user(user)
            with traced_span("auth.login.success", user_id=user.id):
                return Response(
                    {
                        "access": str(refresh.access_token),
                        "refresh": str(refresh),
                        "user": UserOut.model_validate(user).model_dump(mode="json"),
                    },
                    status=status.HTTP_200_OK,
                )


class RefreshView(APIView):
    permission_classes = [AllowAny]

    def post(self, request: Request) -> Response:
        with traced_span("auth.refresh"):
            try:
                payload = RefreshInput.model_validate(request.data)
            except PydanticValidationError as exc:
                return _validation_error_response(exc)

            try:
                refresh = RefreshToken(payload.refresh)
                access = str(refresh.access_token)
            except TokenError:
                return Response(
                    {"detail": "Invalid or expired refresh token."},
                    status=status.HTTP_401_UNAUTHORIZED,
                )

            return Response({"access": access}, status=status.HTTP_200_OK)


class MeView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        with traced_span("auth.me", user_id=request.user.id):
            return Response(
                UserOut.model_validate(request.user).model_dump(mode="json"),
                status=status.HTTP_200_OK,
            )
