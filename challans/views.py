from django.shortcuts import render, get_object_or_404, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import HttpResponse
from django.utils import timezone
from .models import Challan, Payment
from .pdf_generator import generate_challan_pdf
from accounts.access import user_can_access_vehicle
import uuid

PAYMENT_METHODS_UI = [
    ('upi', 'UPI', 'smartphone'),
    ('card', 'Card', 'credit-card'),
    ('netbanking', 'Banking', 'landmark'),
    ('cash', 'Cash', 'banknote'),
]


def _can_access_challan(user, challan):
    if not user.is_authenticated:
        return False
    return user_can_access_vehicle(user, challan.violation.vehicle)


def _pay_context(challan, form_state=None):
    form_state = form_state or {}
    return {
        'challan': challan,
        'payment_methods_ui': PAYMENT_METHODS_UI,
        'selected_payment_method': form_state.get('payment_method', 'upi'),
        'upi_id': form_state.get('upi_id', ''),
        'card_number': form_state.get('card_number', ''),
        'netbanking_reference': form_state.get('netbanking_reference', ''),
    }


@login_required
def challan_detail(request, challan_number):
    challan = get_object_or_404(Challan, challan_number=challan_number)
    if not _can_access_challan(request.user, challan):
        messages.error(request, 'You do not have permission to view this challan.')
        return redirect('user:challans')
    return render(request, 'challans/detail.html', {'challan': challan})


@login_required
def pay_challan(request, challan_number):
    challan = get_object_or_404(Challan, challan_number=challan_number)
    if not _can_access_challan(request.user, challan):
        messages.error(request, 'You do not have permission to pay this challan.')
        return redirect('user:challans')

    if challan.status == 'paid':
        messages.info(request, 'This challan has already been paid.')
        return redirect('user:challans')
    if challan.status in {'waived', 'disputed'}:
        messages.info(request, f'This challan cannot be paid while it is marked as {challan.get_status_display().lower()}.')
        return redirect('user:challans')

    if request.method == 'POST':
        payment_method = request.POST.get('payment_method', '').strip()
        upi_id = request.POST.get('upi_id', '').strip()
        card_number = request.POST.get('card_number', '').strip()
        netbanking_reference = request.POST.get('netbanking_reference', '').strip()
        form_state = {
            'payment_method': payment_method,
            'upi_id': upi_id,
            'card_number': card_number,
            'netbanking_reference': netbanking_reference,
        }

        if payment_method not in dict(Payment.PAYMENT_METHODS):
            messages.error(request, 'Please select a valid payment method.')
            return render(request, 'challans/pay.html', _pay_context(challan, form_state))

        if payment_method == 'upi' and not upi_id:
            messages.error(request, 'Please enter a valid UPI ID.')
            return render(request, 'challans/pay.html', _pay_context(challan, form_state))

        if payment_method == 'card' and len(card_number.replace(' ', '')) < 12:
            messages.error(request, 'Please enter a valid card number.')
            return render(request, 'challans/pay.html', _pay_context(challan, form_state))

        if payment_method == 'netbanking' and not netbanking_reference:
            messages.error(request, 'Please enter a bank reference or bank name.')
            return render(request, 'challans/pay.html', _pay_context(challan, form_state))

        # Simulate payment processing
        payment, _ = Payment.objects.update_or_create(
            challan=challan,
            defaults={
                'amount_paid': challan.fine_amount,
                'payment_method': payment_method,
                'status': 'completed',
                'transaction_id': f"TXN{uuid.uuid4().hex[:10].upper()}",
            }
        )
        messages.success(request, f'Payment successful! Transaction ID: {payment.transaction_id}')
        return redirect('user:payment_success', payment.transaction_id)

    return render(request, 'challans/pay.html', _pay_context(challan))


@login_required
def payment_receipt(request, transaction_id):
    payment = get_object_or_404(Payment, transaction_id=transaction_id)
    if not _can_access_challan(request.user, payment.challan):
        messages.error(request, 'You do not have permission to view this receipt.')
        return redirect('user:challans')
    return render(request, 'challans/receipt.html', {'payment': payment})


@login_required
def download_challan_pdf(request, challan_number):
    challan = get_object_or_404(Challan, challan_number=challan_number)
    if not _can_access_challan(request.user, challan):
        messages.error(request, 'You do not have permission to download this challan.')
        return redirect('user:challans')
    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="challan_{challan_number}.pdf"'
    generate_challan_pdf(response, challan)
    return response


@login_required
def download_receipt_pdf(request, transaction_id):
    payment = get_object_or_404(Payment, transaction_id=transaction_id)
    if not _can_access_challan(request.user, payment.challan):
        messages.error(request, 'You do not have permission to download this receipt.')
        return redirect('user:challans')
    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="receipt_{transaction_id}.pdf"'
    from .pdf_generator import generate_receipt_pdf
    generate_receipt_pdf(response, payment)
    return response
