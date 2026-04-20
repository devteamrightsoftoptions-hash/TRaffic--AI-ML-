/* Main JS for Frontend Interactions */

document.addEventListener('DOMContentLoaded', function() {
    console.log("Traffic Safety System UI Initialized...");

    // Sidebar Toggle for Mobile Views
    const sidebar = document.querySelector('.sidebar');
    const toggle = document.querySelector('.sidebar-toggle');
    if (toggle && sidebar) {
        toggle.addEventListener('click', () => {
            sidebar.classList.toggle('active');
        });
    }

    // Initialize Tooltips / Popovers if using Bootstrap
    var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // Handle Form Submit Micro-animations
    const submitBtn = document.querySelector('button[type="submit"]');
    if (submitBtn) {
        submitBtn.addEventListener('click', () => {
             // submitBtn.innerHTML = '<i class="fa fa-spinner fa-spin ms-2"></i> processing...';
        });
    }
    
});
