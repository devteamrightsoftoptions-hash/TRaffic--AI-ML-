from django.urls import path
from . import views

app_name = 'challans'

urlpatterns = [
    path('<str:challan_number>/', views.challan_detail, name='detail'),
    path('<str:challan_number>/pay/', views.pay_challan, name='pay'),
    path('receipt/<str:transaction_id>/', views.payment_receipt, name='receipt'),
    path('<str:challan_number>/download/', views.download_challan_pdf, name='download_pdf'),
    path('receipt/<str:transaction_id>/download/', views.download_receipt_pdf, name='download_receipt'),
]
