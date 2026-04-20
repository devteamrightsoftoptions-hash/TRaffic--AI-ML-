from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime


def generate_challan_pdf(buffer, challan):
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []

    # Header
    title_style = ParagraphStyle('Title', parent=styles['Title'], fontSize=18, spaceAfter=6,
                                  textColor=colors.HexColor('#1a1a2e'), alignment=TA_CENTER)
    subtitle_style = ParagraphStyle('Subtitle', parent=styles['Normal'], fontSize=10,
                                     textColor=colors.grey, alignment=TA_CENTER)
    normal_style = ParagraphStyle('Normal', parent=styles['Normal'], fontSize=11, spaceAfter=4)
    header_style = ParagraphStyle('Header', parent=styles['Normal'], fontSize=12, fontName='Helvetica-Bold')

    story.append(Paragraph("TRAFFIC CHALLAN", title_style))
    story.append(Paragraph("Intelligent Smart Traffic Safety System", subtitle_style))
    story.append(Paragraph("Government of India - Traffic Authority", subtitle_style))
    story.append(Spacer(1, 0.2*inch))

    # Challan Info Table
    violation = challan.violation
    vehicle = violation.vehicle

    data = [
        ['Challan Number:', challan.challan_number, 'Issue Date:', challan.issued_date.strftime('%d/%m/%Y')],
        ['Vehicle Plate:', vehicle.plate_number, 'Due Date:', challan.due_date.strftime('%d/%m/%Y')],
        ['Owner Name:', vehicle.owner_name, 'Status:', challan.status.upper()],
        ['Vehicle Type:', vehicle.vehicle_type.upper(), 'Junction:', str(violation.junction or 'N/A')],
        ['Violation Type:', violation.get_violation_type_display(), 'Time:', violation.timestamp.strftime('%d/%m/%Y %H:%M')],
        ['Fine Amount:', f'Rs. {challan.fine_amount}', '', ''],
    ]

    table = Table(data, colWidths=[1.5*inch, 2*inch, 1.5*inch, 2*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e63946')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.3*inch))

    # Fine Amount Box
    fine_style = ParagraphStyle('Fine', parent=styles['Normal'], fontSize=16, fontName='Helvetica-Bold',
                                 textColor=colors.HexColor('#e63946'), alignment=TA_CENTER)
    story.append(Paragraph(f"TOTAL FINE AMOUNT: Rs. {challan.fine_amount}/-", fine_style))
    story.append(Spacer(1, 0.2*inch))

    # Payment instructions
    story.append(Paragraph("Payment Instructions:", header_style))
    story.append(Paragraph("1. Pay online at traffic.gov.in/pay or visit the nearest traffic office.", normal_style))
    story.append(Paragraph("2. Mention Challan Number while making payment.", normal_style))
    story.append(Paragraph("3. Failure to pay within due date may result in doubled fine.", normal_style))
    story.append(Spacer(1, 0.2*inch))
    story.append(Paragraph("This is a computer-generated challan. Digital signature valid.", subtitle_style))

    doc.build(story)


def generate_receipt_pdf(buffer, payment):
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle('Title', parent=styles['Title'], fontSize=18, spaceAfter=6,
                                  textColor=colors.HexColor('#2d6a4f'), alignment=TA_CENTER)
    subtitle_style = ParagraphStyle('Subtitle', parent=styles['Normal'], fontSize=10,
                                     textColor=colors.grey, alignment=TA_CENTER)

    story.append(Paragraph("PAYMENT RECEIPT", title_style))
    story.append(Paragraph("Intelligent Smart Traffic Safety System", subtitle_style))
    story.append(Spacer(1, 0.2*inch))

    challan = payment.challan
    violation = challan.violation

    data = [
        ['Receipt Number:', payment.receipt_number, 'Payment Date:', payment.payment_date.strftime('%d/%m/%Y %H:%M')],
        ['Transaction ID:', payment.transaction_id, 'Payment Method:', payment.payment_method.upper()],
        ['Challan Number:', challan.challan_number, 'Amount Paid:', f'Rs. {payment.amount_paid}'],
        ['Vehicle Plate:', violation.vehicle.plate_number, 'Status:', 'PAID'],
    ]

    table = Table(data, colWidths=[1.5*inch, 2*inch, 1.5*inch, 2*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d6a4f')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.3*inch))

    paid_style = ParagraphStyle('Paid', parent=styles['Normal'], fontSize=20, fontName='Helvetica-Bold',
                                 textColor=colors.HexColor('#2d6a4f'), alignment=TA_CENTER)
    story.append(Paragraph("PAYMENT SUCCESSFUL", paid_style))
    story.append(Spacer(1, 0.2*inch))
    story.append(Paragraph("Thank you for complying with traffic rules.", subtitle_style))
    story.append(Paragraph("This is a computer-generated receipt.", subtitle_style))

    doc.build(story)
