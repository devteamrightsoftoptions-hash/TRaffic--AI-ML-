from django import forms
from django.utils import timezone

from .models import UserViolationReport


class UserViolationReportForm(forms.ModelForm):
    incident_time = forms.DateTimeField(
        widget=forms.DateTimeInput(attrs={'type': 'datetime-local'}),
    )

    class Meta:
        model = UserViolationReport
        fields = [
            'report_type',
            'plate_number',
            'junction',
            'location',
            'incident_time',
            'description',
            'proof_file',
            'contact_phone',
        ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['incident_time'].initial = timezone.localtime().replace(second=0, microsecond=0)
        self.fields['report_type'].widget.attrs.update({
            'class': 'w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm font-semibold text-slate-700 outline-none focus:border-indigo-500 focus:bg-white',
        })
        self.fields['plate_number'].widget.attrs.update({
            'class': 'w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm font-semibold uppercase tracking-[0.12em] text-slate-700 outline-none focus:border-indigo-500 focus:bg-white',
            'placeholder': 'Optional plate number',
        })
        self.fields['junction'].widget.attrs.update({
            'class': 'w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm font-semibold text-slate-700 outline-none focus:border-indigo-500 focus:bg-white',
        })
        self.fields['location'].widget.attrs.update({
            'class': 'w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm font-semibold text-slate-700 outline-none focus:border-indigo-500 focus:bg-white',
            'placeholder': 'Road, landmark, or junction name',
        })
        self.fields['incident_time'].widget.attrs.update({
            'class': 'w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm font-semibold text-slate-700 outline-none focus:border-indigo-500 focus:bg-white',
        })
        self.fields['description'].widget.attrs.update({
            'class': 'w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm font-semibold text-slate-700 outline-none focus:border-indigo-500 focus:bg-white min-h-[160px]',
            'placeholder': 'Describe what happened, who was involved, and why this should be reviewed.',
        })
        self.fields['proof_file'].widget.attrs.update({
            'class': 'w-full rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-4 py-4 text-sm font-semibold text-slate-600 outline-none focus:border-indigo-500 focus:bg-white',
            'accept': 'image/*,video/*,.pdf',
        })
        self.fields['contact_phone'].widget.attrs.update({
            'class': 'w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm font-semibold text-slate-700 outline-none focus:border-indigo-500 focus:bg-white',
            'placeholder': 'Contact number for follow-up',
        })

    def clean_plate_number(self):
        value = self.cleaned_data.get('plate_number', '')
        return ''.join(char for char in value.upper() if char.isalnum() or char == '-')
