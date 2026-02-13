// Main Application Logic

class CodeLearnApp {
    constructor() {
        this.currentSection = 'home';
        this.isLoading = false;
        this.init();
    }

    init() {
        this.setupEventListeners();
        this.setupSmoothScrolling();
        this.setupNavigation();
        this.setupAnimations();
        this.handleInitialLoad();
    }

    setupEventListeners() {
        // Navigation links
        document.querySelectorAll('.navbar-nav .nav-link').forEach(link => {
            link.addEventListener('click', (e) => {
                e.preventDefault();
                const target = link.getAttribute('href');
                this.navigateToSection(target);
            });
        });

        // CTA buttons
        document.querySelectorAll('a[href^="#"]').forEach(link => {
            link.addEventListener('click', (e) => {
                e.preventDefault();
                const target = link.getAttribute('href');
                this.navigateToSection(target);
            });
        });

        // Window scroll event for navbar
        window.addEventListener('scroll', () => {
            this.handleScroll();
        });

        // Window resize event
        window.addEventListener('resize', () => {
            this.handleResize();
        });

        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => {
            this.handleKeyboardShortcuts(e);
        });
    }

    setupSmoothScrolling() {
        // Enhanced smooth scrolling with offset for fixed navbar
        const navbarHeight = document.querySelector('.navbar').offsetHeight;
        
        document.querySelectorAll('a[href^="#"]').forEach(anchor => {
            anchor.addEventListener('click', function (e) {
                e.preventDefault();
                const target = document.querySelector(this.getAttribute('href'));
                
                if (target) {
                    const targetPosition = target.offsetTop - navbarHeight - 20;
                    
                    window.scrollTo({
                        top: targetPosition,
                        behavior: 'smooth'
                    });
                }
            });
        });
    }

    setupNavigation() {
        // Active navigation highlighting
        const sections = document.querySelectorAll('section[id]');
        const navLinks = document.querySelectorAll('.navbar-nav .nav-link');

        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const id = entry.target.getAttribute('id');
                    this.updateActiveNavLink(id);
                }
            });
        }, {
            threshold: 0.3,
            rootMargin: '-100px 0px -100px 0px'
        });

        sections.forEach(section => {
            observer.observe(section);
        });
    }

    updateActiveNavLink(activeId) {
        const navLinks = document.querySelectorAll('.navbar-nav .nav-link');
        
        navLinks.forEach(link => {
            link.classList.remove('active');
            if (link.getAttribute('href') === `#${activeId}`) {
                link.classList.add('active');
            }
        });

        this.currentSection = activeId;
    }

    setupAnimations() {
        // Intersection Observer for animations
        const animateElements = document.querySelectorAll('.course-card, .feature-card');
        
        const animationObserver = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('fade-in-up');
                    animationObserver.unobserve(entry.target);
                }
            });
        }, {
            threshold: 0.1,
            rootMargin: '0px 0px -50px 0px'
        });

        animateElements.forEach(element => {
            animationObserver.observe(element);
        });

        // Typing animation for hero code
        this.startTypingAnimation();
    }

    startTypingAnimation() {
        const codeElement = document.querySelector('.code-content code');
        if (!codeElement) return;

        const originalText = codeElement.textContent;
        const lines = originalText.split('\n');
        let currentLineIndex = 0;
        let currentCharIndex = 0;
        let isDeleting = false;

        codeElement.textContent = '';

        const typeWriter = () => {
            if (currentLineIndex < lines.length) {
                const currentLine = lines[currentLineIndex];
                
                if (!isDeleting && currentCharIndex < currentLine.length) {
                    codeElement.textContent += currentLine.charAt(currentCharIndex);
                    currentCharIndex++;
                    setTimeout(typeWriter, 50);
                } else if (!isDeleting && currentCharIndex === currentLine.length) {
                    if (currentLineIndex < lines.length - 1) {
                        codeElement.textContent += '\n';
                        currentLineIndex++;
                        currentCharIndex = 0;
                        setTimeout(typeWriter, 200);
                    } else {
                        // Finished typing, wait and restart
                        setTimeout(() => {
                            codeElement.textContent = '';
                            currentLineIndex = 0;
                            currentCharIndex = 0;
                            setTimeout(typeWriter, 1000);
                        }, 3000);
                    }
                }
            }
        };

        // Start typing animation after a delay
        setTimeout(typeWriter, 2000);
    }

    navigateToSection(target) {
        const section = document.querySelector(target);
        if (!section) return;

        const navbarHeight = document.querySelector('.navbar').offsetHeight;
        const targetPosition = section.offsetTop - navbarHeight - 20;

        window.scrollTo({
            top: targetPosition,
            behavior: 'smooth'
        });

        // Update URL without triggering page reload
        history.pushState(null, null, target);
    }

    handleScroll() {
        const navbar = document.querySelector('.navbar');
        const scrollTop = window.pageYOffset;

        // Add/remove navbar background on scroll
        if (scrollTop > 50) {
            navbar.classList.add('scrolled');
        } else {
            navbar.classList.remove('scrolled');
        }

        // Show/hide scroll to top button
        this.toggleScrollToTopButton(scrollTop);
    }

    toggleScrollToTopButton(scrollTop) {
        let scrollButton = document.getElementById('scroll-to-top');
        
        if (!scrollButton) {
            scrollButton = this.createScrollToTopButton();
        }

        if (scrollTop > 300) {
            scrollButton.style.display = 'flex';
            setTimeout(() => scrollButton.classList.add('visible'), 10);
        } else {
            scrollButton.classList.remove('visible');
            setTimeout(() => {
                if (!scrollButton.classList.contains('visible')) {
                    scrollButton.style.display = 'none';
                }
            }, 300);
        }
    }

    createScrollToTopButton() {
        const button = document.createElement('button');
        button.id = 'scroll-to-top';
        button.className = 'scroll-to-top';
        button.innerHTML = '<i class="bi bi-arrow-up"></i>';
        button.style.cssText = `
            position: fixed;
            bottom: 100px;
            right: 20px;
            width: 50px;
            height: 50px;
            background: var(--primary-color);
            color: white;
            border: none;
            border-radius: 50%;
            display: none;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            z-index: 999;
            transition: all 0.3s ease;
            opacity: 0;
            transform: translateY(20px);
        `;

        button.addEventListener('click', () => {
            window.scrollTo({
                top: 0,
                behavior: 'smooth'
            });
        });

        // Add hover effects
        button.addEventListener('mouseenter', () => {
            button.style.transform = 'translateY(-2px) scale(1.1)';
            button.style.boxShadow = '0 4px 15px rgba(0, 0, 0, 0.2)';
        });

        button.addEventListener('mouseleave', () => {
            button.style.transform = 'translateY(0) scale(1)';
            button.style.boxShadow = 'none';
        });

        // Add visible class styles
        const style = document.createElement('style');
        style.textContent = `
            .scroll-to-top.visible {
                opacity: 1 !important;
                transform: translateY(0) !important;
            }
        `;
        document.head.appendChild(style);

        document.body.appendChild(button);
        return button;
    }

    handleResize() {
        // Handle responsive behavior
        const navbar = document.querySelector('.navbar-collapse');
        if (window.innerWidth > 992 && navbar.classList.contains('show')) {
            navbar.classList.remove('show');
        }
    }

    handleKeyboardShortcuts(e) {
        // Keyboard shortcuts for better accessibility
        if (e.ctrlKey || e.metaKey) {
            switch(e.key) {
                case '/':
                    e.preventDefault();
                    if (window.chatWidget) {
                        window.chatWidget.openChat();
                        window.chatWidget.chatInput.focus();
                    }
                    break;
                case 'k':
                    e.preventDefault();
                    this.navigateToSection('#courses');
                    break;
            }
        }

        // Escape key to close modals/chat
        if (e.key === 'Escape') {
            if (window.chatWidget && window.chatWidget.isOpen) {
                window.chatWidget.closeChat();
            }
        }
    }

    handleInitialLoad() {
        // Handle initial page load and URL hash
        const hash = window.location.hash;
        if (hash) {
            setTimeout(() => {
                this.navigateToSection(hash);
            }, 500);
        }

        // Add loading complete class
        document.body.classList.add('loaded');

        // Initialize tooltips if Bootstrap is available
        if (typeof bootstrap !== 'undefined') {
            const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
            tooltipTriggerList.map(function (tooltipTriggerEl) {
                return new bootstrap.Tooltip(tooltipTriggerEl);
            });
        }

        // Show welcome notification in chat after delay
        setTimeout(() => {
            if (window.chatWidget) {
                window.chatWidget.addNotification("Welcome to CodeLearn! Click here if you need any help getting started.");
            }
        }, 3000);
    }

    // Utility methods
    showLoading() {
        this.isLoading = true;
        document.body.classList.add('loading');
    }

    hideLoading() {
        this.isLoading = false;
        document.body.classList.remove('loading');
    }

    showToast(message, type = 'info') {
        // Create toast notification
        const toast = document.createElement('div');
        toast.className = `toast align-items-center text-white bg-${type} border-0`;
        toast.setAttribute('role', 'alert');
        toast.innerHTML = `
            <div class="d-flex">
                <div class="toast-body">${message}</div>
                <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
            </div>
        `;

        // Add to toast container or create one
        let toastContainer = document.querySelector('.toast-container');
        if (!toastContainer) {
            toastContainer = document.createElement('div');
            toastContainer.className = 'toast-container position-fixed top-0 end-0 p-3';
            document.body.appendChild(toastContainer);
        }

        toastContainer.appendChild(toast);

        // Show toast
        if (typeof bootstrap !== 'undefined') {
            const bsToast = new bootstrap.Toast(toast);
            bsToast.show();
        }
    }
}

// Initialize app when DOM is loaded
let app;
document.addEventListener('DOMContentLoaded', () => {
    app = new CodeLearnApp();
});

// Export for global access
window.CodeLearnApp = CodeLearnApp;
